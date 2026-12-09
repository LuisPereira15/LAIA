"""FastAPI inference service: loads the production model and serves /classify and /labels.

Built to survive real leaderboard traffic: it never rejects a batch for
malformed input. Missing, null or invalid fields are imputed to safe, in-range
defaults so the bundled preprocessing pipeline always accepts the row, and any
instance the model still cannot score falls back to a default label. Every
request therefore returns exactly one valid label per instance.
"""

# Shim: fastapi 0.162 calls opentelemetry._logs.get_logger with legacy
# positional args that OTel 1.46 no longer accepts. Wrap it so the app works.
from opentelemetry import _logs as _otel_logs
_original_get_logger = _otel_logs.get_logger
_otel_logs.get_logger = lambda name, *args, **kwargs: _original_get_logger(name)

import asyncio
import json
import logging
import sqlite3
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from mlflow import MlflowClient
from sklearn.pipeline import Pipeline

from src.api.schemas import ClassifyRequest, ClassifyResponse, LabelsRequest
from src.api.settings import settings
from src.monitoring.flights import prediction_batch
from src.monitoring.prometheus import DailyReportCollector
from src.monitoring.store import Journal
from prometheus_client import REGISTRY, Counter, Histogram, make_asgi_app
from time import perf_counter

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
logger = logging.getLogger('flight_api')

VALID_LABELS = {'on_time', 'moderate_delay', 'severe_delay'}

# Returned when an instance cannot be scored at all. on_time is the majority
# class, so it is the safest guess.
FALLBACK_LABEL = 'on_time'

# Safe, in-range defaults for every model input. Used to impute missing, null
# or invalid values. Unknown airports/airlines are handled by the model as
# unseen categories; a neutral date/time/distance keeps the row scorable.
DEFAULTS: dict[str, object] = {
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

# --- Debug-only raw-request capture ----------------------------------------
# Writes the first N bodies received at /classify and /labels to a JSONL file,
# so we can inspect what the leaderboard actually sends without touching the
# scoring hot path. Gated by settings.capture_raw_requests.
CAPTURE_DIR = Path('/app/logs/raw_requests')
CAPTURE_PATHS = ('/classify', '/labels')
_capture_counters: dict[str, int] = {path: 0 for path in CAPTURE_PATHS}
_capture_lock = threading.Lock()


def _write_capture(path: str, body_bytes: bytes, client_ip: str) -> None:
    """Append one JSONL record with the raw body. Runs in a worker thread."""
    try:
        CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
        today = datetime.now(timezone.utc).strftime('%Y-%m-%d')
        out_file = CAPTURE_DIR / f'{today}.jsonl'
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
        with out_file.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    except Exception:
        logger.exception('Failed to persist raw capture for %s', path)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model once at startup; the API does not start without it."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    version = MlflowClient().get_model_version_by_alias(settings.model_name, settings.model_alias).version
    model_uri = f'models:/{settings.model_name}/{version}'
    logger.info('Loading %s (alias @%s -> version %s)', model_uri, settings.model_alias, version)
    app.state.model = mlflow.sklearn.load_model(model_uri)
    app.state.model_version = version
    path = settings.monitor_db
    app.state.journal = Journal(path) if path else None
    logger.info('Model loaded: %s version %s', settings.model_name, version)
    if path:
        collector = DailyReportCollector(Path(path).parent / 'flight-days')
        REGISTRY.register(collector)
        try:
            yield
        finally:
            REGISTRY.unregister(collector)
    else:
        yield


app = FastAPI(title='Flight Delay Severity API', version='2.0.0', lifespan=lifespan)
app.mount('/metrics', make_asgi_app())
latency = Histogram('flight_api_request_seconds', 'Request duration', ['route', 'status'])
storage_errors = Counter('flight_monitor_storage_errors', 'Failed prediction writes')


@app.middleware('http')
async def observe_latency(request: Request, call_next):
    route = request.url.path
    if route not in CAPTURE_PATHS:
        return await call_next(request)
    start = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        latency.labels(route, str(status)).observe(perf_counter() - start)

@app.middleware('http')
async def capture_raw_body(request: Request, call_next):
    """Save the first N raw bodies of /classify and /labels for debugging.

    The body is read before the handler runs; Starlette caches it so the
    downstream handler can still parse it with Pydantic. Writing to disk is
    offloaded to a worker thread and fire-and-forget: a capture failure must
    never block or slow the scoring path.
    """
    path = request.url.path
    should_capture = (
        settings.capture_raw_requests
        and path in _capture_counters
    )
    if should_capture:
        with _capture_lock:
            slot_taken = _capture_counters[path] < settings.capture_raw_max
            if slot_taken:
                _capture_counters[path] += 1
        if slot_taken:
            try:
                body_bytes = await request.body()
                client_ip = request.client.host if request.client else 'unknown'
                asyncio.create_task(
                    asyncio.to_thread(_write_capture, path, body_bytes, client_ip)
                )
            except Exception:
                logger.exception('Failed to read raw body for %s', path)
    return await call_next(request)


def clean_value(field: str, raw: object) -> object:
    """Return the cleaned input, or None if the model needs a default."""
    if raw is None:
        return None
    try:
        if field in ('CRS_DEP_TIME', 'CRS_ARR_TIME'):
            value = int(float(raw))
            valid = (0 <= value <= 2359 and value % 100 < 60) or value == 2400
            return value if valid else None
        if field == 'OP_CARRIER_AIRLINE_ID':
            value = int(float(raw))
            return value if value > 0 else None
        if field == 'DISTANCE':
            value = float(raw)
            return value if value > 0 else None
        if field == 'FL_DATE':
            text = str(raw)
            date.fromisoformat(text)  # raises if not a YYYY-MM-DD date
            return text
        text = str(raw).strip()  # ORIGIN, DEST and the state codes
        return text if text else None
    except (ValueError, TypeError, OverflowError):
        return None


def build_input_frame(instances: list) -> tuple[pd.DataFrame, list[list[str]]]:
    """Prepare model inputs and record which fields needed a default per flight."""
    rows = []
    imputations = []
    for instance in instances:
        row = {}
        missing = []
        for field, default in DEFAULTS.items():
            value = clean_value(field, getattr(instance, field, None))
            if value is None:
                missing.append(field)
                value = default
            row[field] = value
        rows.append(row)
        imputations.append(missing)
    return pd.DataFrame(rows, columns=list(DEFAULTS)), imputations


def safe_label(label: object) -> str:
    """Coerce a prediction to one of the three valid categories."""
    text = str(label)
    return text if text in VALID_LABELS else FALLBACK_LABEL


def classify_frame(model: Pipeline, frame: pd.DataFrame) -> tuple[list[str], list[bool]]:
    """Predict the whole batch; if that fails, predict row by row with a fallback.

    Guarantees exactly one valid label per row, whatever the input.
    """
    try:
        raw = model.predict(frame)
        if len(raw) != len(frame):
            raise ValueError('Prediction count differs from flight count')
        return [safe_label(label) for label in raw], [str(label) not in VALID_LABELS for label in raw]
    except Exception:
        logger.exception('Batch prediction failed; falling back to per-row prediction')
    labels: list[str] = []
    fallbacks = []
    for position in range(len(frame)):
        try:
            raw = model.predict(frame.iloc[[position]])[0]
            labels.append(safe_label(raw))
            fallbacks.append(str(raw) not in VALID_LABELS)
        except Exception:
            logger.exception('Row %d could not be scored; using fallback label', position)
            labels.append(FALLBACK_LABEL)
            fallbacks.append(True)
    return labels, fallbacks


@app.get('/health')
def health() -> dict:
    """Report that the API is up and which model version it serves."""
    return {'status': 'ok', 'model': settings.model_name,
            'alias': settings.model_alias, 'version': str(app.state.model_version)}


@app.post('/classify', response_model=ClassifyResponse)
def classify(request: ClassifyRequest) -> ClassifyResponse:
    """Classify a batch of flights. Never rejects: unscorable rows get a fallback label."""
    if not request.instances:
        return ClassifyResponse(classifications=[])
    journal = getattr(app.state, 'journal', None)
    frame, imputations = build_input_frame(request.instances)
    predictions, fallbacks = classify_frame(app.state.model, frame)
    if journal:
        try:
            batch = prediction_batch(request.instances, predictions, fallbacks, imputations, app.state.model_version)
            journal.append('prediction', request, batch)
        except (sqlite3.Error, ValueError, TypeError):
            storage_errors.inc()
            logger.exception('Could not persist predictions for %s', request.request_id)
    logger.info('Classified %d flights (mode=%s, request_id=%s)',
                len(predictions), request.mode, request.request_id)
    return ClassifyResponse(classifications=predictions)


@app.post('/labels')
def labels(request: LabelsRequest) -> dict:
    """Acknowledge feedback once it is durable when monitoring is enabled."""
    journal = getattr(app.state, 'journal', None)
    if journal:
        try:
            journal.append('labels', request, request.model_dump(mode='json'))
        except sqlite3.Error as exc:
            logger.exception('Could not persist labels for %s', request.request_id)
            raise HTTPException(status_code=503, detail='Label storage unavailable') from exc
    count = len(request.labels) if request.labels is not None else 0
    logger.info('Received %d labels (mode=%s, request_id=%s)', count, request.mode, request.request_id)
    return {'status': 'ok', 'received': count}


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Last-resort handler: log and return a generic 500 (classify avoids this path)."""
    logger.exception('Unexpected error on %s %s', request.method, request.url.path)
    return JSONResponse(status_code=500, content={'detail': 'Internal server error'})
