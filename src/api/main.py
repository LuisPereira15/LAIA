"""Load the registered flight model, serve predictions, and record feedback."""

import asyncio
import json
import logging
import sqlite3
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from time import perf_counter

from opentelemetry import _logs as _otel_logs

_original_get_logger = _otel_logs.get_logger


def _get_otel_logger(name, *_args, **_kwargs):
    """Adapt FastAPI's legacy logger call to OpenTelemetry's current signature."""
    return _original_get_logger(name)


# Apply the compatibility wrapper before importing FastAPI or MLflow.
_otel_logs.get_logger = _get_otel_logger

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from mlflow import MlflowClient
from prometheus_client import REGISTRY, Counter, Histogram, make_asgi_app
from sklearn.pipeline import Pipeline

from src.api.schemas import ClassifyRequest, ClassifyResponse, FlightInstance, LabelsRequest
from src.api.settings import settings
from src.monitoring.flights import prediction_batch
from src.monitoring.prometheus import DailyReportCollector
from src.monitoring.store import Journal

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
logger = logging.getLogger('flight_api')

VALID_LABELS = {'on_time', 'moderate_delay', 'severe_delay'}
FALLBACK_LABEL = 'on_time'  # The majority class in the training data.

# Dictionary order defines the columns passed to the model.
MODEL_INPUT_DEFAULTS: dict[str, str | int | float] = {
    'FL_DATE': '2024-01-01',
    'OP_CARRIER_AIRLINE_ID': 999999,
    'ORIGIN': 'UNK',
    'ORIGIN_STATE_ABR': 'UNK',
    'DEST': 'UNK',
    'DEST_STATE_ABR': 'UNK',
    'CRS_DEP_TIME': 0,
    'CRS_ARR_TIME': 0,
    'DISTANCE': 800.0,
}

MONITORED_PATHS = ('/classify', '/labels')
CAPTURE_DIR = Path('/app/logs/raw_requests')
_capture_counters: dict[str, int] = {path: 0 for path in MONITORED_PATHS}
_capture_lock = threading.Lock()


def _write_capture(path: str, body_bytes: bytes, client_ip: str) -> None:
    """Append one JSONL record with the raw body. Runs in a worker thread."""
    try:
        CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
        today = datetime.now(timezone.utc).strftime('%Y-%m-%d')
        capture_file = CAPTURE_DIR / f'{today}.jsonl'
        try:
            body = json.loads(body_bytes.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError):
            body = {'_unparsed_preview': body_bytes[:4096].decode('utf-8', errors='replace')}
        record = {
            'ts': datetime.now(timezone.utc).isoformat(),
            'path': path,
            'ip': client_ip,
            'body': body,
        }
        with capture_file.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    except Exception:
        logger.exception('Failed to persist raw capture for %s', path)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model at startup and manage the optional metrics collector."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    model_version = MlflowClient().get_model_version_by_alias(
        settings.model_name, settings.model_alias
    )
    version = model_version.version
    model_uri = f'models:/{settings.model_name}/{version}'
    logger.info('Loading %s (alias @%s -> version %s)', model_uri, settings.model_alias, version)
    app.state.model = mlflow.sklearn.load_model(model_uri)
    app.state.model_version = version

    monitor_db = settings.monitor_db
    app.state.journal = Journal(monitor_db) if monitor_db else None
    logger.info('Model loaded: %s version %s', settings.model_name, version)
    if not monitor_db:
        yield
        return

    collector = DailyReportCollector(Path(monitor_db).parent / 'flight-days')
    REGISTRY.register(collector)
    try:
        yield
    finally:
        REGISTRY.unregister(collector)


app = FastAPI(title='Flight Delay Severity API', version='2.0.0', lifespan=lifespan)
app.mount('/metrics', make_asgi_app())
latency = Histogram('flight_api_request_seconds', 'Request duration', ['route', 'status'])
storage_errors = Counter('flight_monitor_storage_errors', 'Failed prediction writes')


@app.middleware('http')
async def observe_latency(request: Request, call_next):
    """Record the duration and status of prediction and feedback requests."""
    route = request.url.path
    if route not in MONITORED_PATHS:
        return await call_next(request)

    started_at = perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        latency.labels(route, str(status_code)).observe(perf_counter() - started_at)

@app.middleware('http')
async def capture_raw_body(request: Request, call_next):
    """When enabled, save up to the configured number of bodies per route."""
    path = request.url.path
    if not settings.capture_raw_requests or path not in _capture_counters:
        return await call_next(request)

    with _capture_lock:
        should_capture = _capture_counters[path] < settings.capture_raw_max
        if should_capture:
            _capture_counters[path] += 1
    if not should_capture:
        return await call_next(request)

    try:
        # Starlette caches the body so the endpoint can still read it.
        body_bytes = await request.body()
        client_ip = request.client.host if request.client else 'unknown'
        asyncio.create_task(asyncio.to_thread(_write_capture, path, body_bytes, client_ip))
    except Exception:
        logger.exception('Failed to read raw body for %s', path)
    return await call_next(request)


def clean_value(field: str, raw: object) -> str | int | float | None:
    """Convert one model input, returning None when it needs a default."""
    if raw is None:
        return None
    try:
        if field in ('CRS_DEP_TIME', 'CRS_ARR_TIME'):
            hhmm = int(float(raw))
            valid_time = hhmm == 2400 or (0 <= hhmm <= 2359 and hhmm % 100 < 60)
            return hhmm if valid_time else None
        if field == 'OP_CARRIER_AIRLINE_ID':
            value = int(float(raw))
            return value if value > 0 else None
        if field == 'DISTANCE':
            value = float(raw)
            return value if value > 0 else None
        if field == 'FL_DATE':
            text = str(raw)
            date.fromisoformat(text)
            return text
        return str(raw).strip() or None  # Airports and state codes.
    except (ValueError, TypeError, OverflowError):
        return None


def build_input_frame(instances: list[FlightInstance]) -> tuple[pd.DataFrame, list[list[str]]]:
    """Prepare model inputs and record which fields needed a default per flight."""
    rows = []
    imputations = []
    for instance in instances:
        row = {}
        imputed_fields = []
        for field, default in MODEL_INPUT_DEFAULTS.items():
            value = clean_value(field, getattr(instance, field, None))
            if value is None:
                imputed_fields.append(field)
                value = default
            row[field] = value
        rows.append(row)
        imputations.append(imputed_fields)
    return pd.DataFrame(rows, columns=list(MODEL_INPUT_DEFAULTS)), imputations


def _label_and_fallback(raw_label: object) -> tuple[str, bool]:
    """Return the label and whether the model output had to be replaced."""
    label = str(raw_label)
    if label in VALID_LABELS:
        return label, False
    return FALLBACK_LABEL, True


def classify_frame(model: Pipeline, frame: pd.DataFrame) -> tuple[list[str], list[bool]]:
    """Predict the batch, retry individual rows on failure, and track fallbacks."""
    try:
        raw_predictions = model.predict(frame)
        if len(raw_predictions) != len(frame):
            raise ValueError('Prediction count differs from flight count')
        results = [_label_and_fallback(label) for label in raw_predictions]
        return (
            [label for label, _ in results],
            [used_fallback for _, used_fallback in results],
        )
    except Exception:
        logger.exception('Batch prediction failed; falling back to per-row prediction')

    labels = []
    fallbacks = []
    for position in range(len(frame)):
        try:
            raw_label = model.predict(frame.iloc[[position]])[0]
            label, used_fallback = _label_and_fallback(raw_label)
        except Exception:
            logger.exception('Row %d could not be scored; using fallback label', position)
            label, used_fallback = FALLBACK_LABEL, True
        labels.append(label)
        fallbacks.append(used_fallback)
    return labels, fallbacks


@app.get('/health')
def health() -> dict:
    """Report that the API is up and which model version it serves."""
    return {
        'status': 'ok',
        'model': settings.model_name,
        'alias': settings.model_alias,
        'version': str(app.state.model_version),
    }


@app.post('/classify', response_model=ClassifyResponse)
def classify(request: ClassifyRequest) -> ClassifyResponse:
    """Fill missing or invalid fields and return one label per flight in order."""
    if not request.instances:
        return ClassifyResponse(classifications=[])

    frame, imputations = build_input_frame(request.instances)
    predictions, fallbacks = classify_frame(app.state.model, frame)
    journal = getattr(app.state, 'journal', None)
    if journal:
        try:
            batch = prediction_batch(
                request.instances, predictions, fallbacks, imputations, app.state.model_version
            )
            journal.append('prediction', request, batch)
        except (sqlite3.Error, ValueError, TypeError):
            storage_errors.inc()
            logger.exception('Could not persist predictions for %s', request.request_id)
    logger.info(
        'Classified %d flights (mode=%s, request_id=%s)',
        len(predictions), request.mode, request.request_id,
    )
    return ClassifyResponse(classifications=predictions)


@app.post('/labels')
def labels(request: LabelsRequest) -> dict:
    """Store feedback when monitoring is enabled, then acknowledge receipt."""
    journal = getattr(app.state, 'journal', None)
    if journal:
        try:
            journal.append('labels', request, request.model_dump(mode='json'))
        except sqlite3.Error as exc:
            logger.exception('Could not persist labels for %s', request.request_id)
            raise HTTPException(status_code=503, detail='Label storage unavailable') from exc
    count = len(request.labels) if request.labels is not None else 0
    logger.info(
        'Received %d labels (mode=%s, request_id=%s)',
        count, request.mode, request.request_id,
    )
    return {'status': 'ok', 'received': count}


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Log unhandled exceptions and return a generic HTTP 500 response."""
    logger.exception('Unexpected error on %s %s', request.method, request.url.path)
    return JSONResponse(status_code=500, content={'detail': 'Internal server error'})
