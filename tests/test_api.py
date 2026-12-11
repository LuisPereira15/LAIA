"""Unit tests for the inference API's robust /classify and /labels contract.

The API is built to never reject a batch: missing, null or invalid fields are
imputed, and any instance the model cannot score falls back to a default label.
These tests pin that behaviour down.
"""

import os

# The API settings are created when src.api.main is imported. Set local
# defaults first so the import does not depend on a real deployment.
os.environ.setdefault("MLFLOW_TRACKING_URI", "http://mlflow.test:5000")
os.environ.setdefault("MLFLOW_MODEL_NAME", "flight-delay-classifier")
os.environ.setdefault("MODEL_ALIAS", "staging")
os.environ.setdefault("API_MAX_INSTANCES", "100")
os.environ.setdefault("API_BATCH_SIZE", "2")

import sqlite3
from contextlib import closing
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from src.api import main
from src.api.main import FALLBACK_LABEL, app
from src.api.settings import settings
from src.monitoring.daily_report import report_flight_day
from src.monitoring.drift import distance_baseline
from src.monitoring.json_io import write_json
from src.monitoring.report import daily_snapshot
from src.monitoring.store import Journal, read_batch

VALID_LABELS = {"on_time", "moderate_delay", "severe_delay"}


# ============================================================ test doubles


class FakeModel:
    """Deterministic model used by the API unit tests.

    Picks the label from the first flight's ORIGIN, defaulting to on_time
    so unknown airports never surprise the caller.
    """

    def predict(self, frame):
        predictions_by_origin = {
            "ATL": "on_time",
            "JFK": "moderate_delay",
            "ORD": "severe_delay",
        }
        return np.array(
            [predictions_by_origin.get(origin, "on_time") for origin in frame["ORIGIN"]]
        )


# ============================================================ fixtures


@pytest.fixture(autouse=True)
def configure_app_state():
    """Provide a fake loaded model without contacting MLflow."""
    app.state.model = FakeModel()
    app.state.model_version = "7"


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def valid_instance():
    return {
        "FL_DATE": "2025-05-15",
        "OP_CARRIER_AIRLINE_ID": 19805,
        "ORIGIN": "ATL",
        "ORIGIN_STATE_ABR": "GA",
        "DEST": "LAX",
        "DEST_STATE_ABR": "CA",
        "CRS_DEP_TIME": 1430,
        "CRS_ARR_TIME": 1615,
        "DISTANCE": 1946.0,
    }


def _attach_journal(tmp_path, monkeypatch) -> Journal:
    """Install a fresh Journal on app.state and return it."""
    journal = Journal(tmp_path / "events.sqlite")
    monkeypatch.setattr(app.state, "journal", journal, raising=False)
    return journal


# ============================================================ /health


def test_health_reports_served_model(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model": settings.model_name,
        "alias": settings.model_alias,
        "version": "7",
    }


# ============================================================ /classify: contract


def test_classify_returns_one_prediction_per_instance_in_order(client, valid_instance):
    second = valid_instance | {"ORIGIN": "JFK"}
    third = valid_instance | {"ORIGIN": "ORD"}

    response = client.post(
        "/classify",
        json={"instances": [valid_instance, second, third]},
    )

    assert response.status_code == 200
    assert response.json() == {
        "classifications": ["on_time", "moderate_delay", "severe_delay"]
    }


def test_classify_accepts_the_leaderboard_wrapper(client, valid_instance):
    # request_id and mode are read, not rejected.
    response = client.post(
        "/classify",
        json={"request_id": "r-1", "mode": "live", "instances": [valid_instance]},
    )

    assert response.status_code == 200
    assert response.json() == {"classifications": ["on_time"]}


def test_classify_accepts_and_ignores_extra_fields(client, valid_instance):
    instance = valid_instance | {"ARR_DELAY": 42.0, "CANCELLED": 0, "TAIL_NUM": "N1"}

    response = client.post("/classify", json={"instances": [instance]})

    assert response.status_code == 200
    assert response.json() == {"classifications": ["on_time"]}
    assert "X-Ignored-Fields" not in response.headers


def test_classify_empty_instances_returns_empty_list(client):
    response = client.post("/classify", json={"instances": []})

    assert response.status_code == 200
    assert response.json() == {"classifications": []}


def test_classify_missing_instances_key_is_rejected(client):
    # The leaderboard contract requires `instances`; a request without that
    # key is a malformed envelope, not a batch of zero flights.
    response = client.post("/classify", json={"request_id": "r", "mode": "live"})

    assert response.status_code == 422
    body = response.json()
    assert "detail" in body
    # The error names the missing field so the caller can fix the payload.
    assert any(err.get("loc", [])[-1] == "instances" for err in body["detail"])


# ============================================================ /classify: robustness


def test_classify_imputes_invalid_distance(client, valid_instance):
    invalid = valid_instance | {"DISTANCE": 0}

    response = client.post("/classify", json={"instances": [invalid]})

    # Imputed, not rejected: ORIGIN is still ATL, so the label is deterministic.
    assert response.status_code == 200
    assert response.json() == {"classifications": ["on_time"]}


def test_classify_handles_nulls_and_missing_carrier(client):
    # No OP_CARRIER_AIRLINE_ID, several nulls; only ORIGIN carries signal here.
    instance = {
        "FL_DATE": None,
        "OP_UNIQUE_CARRIER": "AA",
        "ORIGIN": "JFK",
        "ORIGIN_STATE_ABR": None,
        "DEST": "MIA",
        "CRS_DEP_TIME": None,
        "DISTANCE": None,
    }

    response = client.post("/classify", json={"instances": [instance]})

    assert response.status_code == 200
    assert response.json() == {"classifications": ["moderate_delay"]}


def test_classify_never_rejects_a_mixed_batch(client, valid_instance):
    clean = valid_instance  # ORIGIN ATL -> on_time
    all_null = {"FL_DATE": None, "ORIGIN": None, "DEST": None}  # ORIGIN UNK -> on_time
    broken = {
        "FL_DATE": "bad-date",
        "OP_CARRIER_AIRLINE_ID": "AA",
        "ORIGIN": "ORD",  # -> severe_delay
        "CRS_DEP_TIME": 1470,
        "DISTANCE": -5,
    }

    response = client.post(
        "/classify",
        json={"mode": "live", "instances": [clean, all_null, broken]},
    )

    assert response.status_code == 200
    labels = response.json()["classifications"]
    assert len(labels) == 3
    assert all(label in VALID_LABELS for label in labels)
    assert labels == ["on_time", "on_time", "severe_delay"]


def test_classify_falls_back_when_model_fails(client, valid_instance):
    class RejectingModel:
        def predict(self, frame):
            raise ValueError("boom")

    app.state.model = RejectingModel()

    response = client.post("/classify", json={"instances": [valid_instance]})

    # Never 422: an unscorable instance gets the fallback label.
    assert response.status_code == 200
    assert response.json() == {"classifications": [FALLBACK_LABEL]}


# ============================================================ /labels


def test_labels_accepts_outcomes_and_returns_200(client):
    payload = {
        "request_id": "r-1",
        "mode": "live",
        "labels": ["on_time", "severe_delay"],
        "outcomes": {"ARR_DELAY": [3, 120], "TAXI_OUT": [12, 20]},
    }

    response = client.post("/labels", json=payload)

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "received": 2}


def test_labels_accepts_minimal_payload(client):
    response = client.post("/labels", json={})

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


# ============================================================ journal + monitoring


def test_three_flights_in_sqlite(client, valid_instance, tmp_path, monkeypatch):
    path = tmp_path / "events.sqlite"
    _attach_journal(tmp_path, monkeypatch)
    batch = {"mode": "sandbox", "request_id": "example"}
    flights = [valid_instance | {"ORIGIN": origin} for origin in ("ATL", "JFK", "ORD")]
    response = client.post("/classify", json={**batch, "instances": flights})
    assert response.status_code == 200
    predictions = response.json()["classifications"]
    assert predictions == ["on_time", "moderate_delay", "severe_delay"]

    # Reopen the file and switch model version before feedback arrives.
    app.state.journal = Journal(path)
    monkeypatch.setattr(app.state, "model_version", "8")

    def check_size(step, size, expected_status):
        with closing(app.state.journal.connect()) as db:
            saved, _, matches, status = read_batch(db, **batch)
        assert saved["version"] == "7"
        assert [row["prediction"] for row in saved["rows"]] == predictions
        assert [row["origin"] for row in saved["rows"]] == ["ATL", "JFK", "ORD"]
        assert [row["flight_day"] for row in saved["rows"]] == [valid_instance["FL_DATE"]] * 3
        assert len(matches) == size
        assert status == expected_status
        print(f"{step} -> sandbox {size}/3 ({status})")
        return matches

    def deliver(mode, labels):
        feedback = {**batch, "mode": mode, "labels": labels}
        assert client.post("/labels", json=feedback).status_code == 200

    check_size("1. SQLite reopened, predictions from version 7", 0, "pending")
    deliver("live", predictions)
    check_size("2. Live labels with the same request_id", 0, "pending")
    deliver("sandbox", ["on_time", "moderate_delay"])
    check_size("3. Incomplete delivery", 0, "unverified")
    actual = ["on_time", "severe_delay", "moderate_delay"]
    deliver("sandbox", actual)
    matches = check_size("4. Complete delivery", 3, "matched")
    assert matches == dict(enumerate(actual))
    deliver("sandbox", actual)
    assert check_size("5. Repeated delivery", 3, "matched") == matches

    with closing(app.state.journal.connect()) as db:
        count, = db.execute(
            "SELECT COUNT(*) FROM events WHERE mode='sandbox' AND kind='labels'"
        ).fetchone()
        assert count == 2  # Incomplete and complete. The retry added no row.
    for i, flight in enumerate(flights):
        print(f"{flight['ORIGIN']} | prediction {predictions[i]} | actual {matches[i]}")


def test_storage_failure_keeps_predictions_but_requests_label_retry(
    client, valid_instance, tmp_path, monkeypatch
):
    journal = _attach_journal(tmp_path, monkeypatch)

    def fail_write(*args):
        raise sqlite3.OperationalError("Storage unavailable")

    monkeypatch.setattr(journal, "append", fail_write)
    response = client.post("/classify", json={"instances": [valid_instance]})
    assert response.status_code == 200
    assert response.json()["classifications"] == ["on_time"]
    assert client.post("/labels", json={"labels": ["on_time"]}).status_code == 503


def test_monitoring_follows_two_flights_across_restart(
    client, valid_instance, tmp_path, monkeypatch
):
    path = tmp_path / "events.sqlite"
    _attach_journal(tmp_path, monkeypatch)
    batch = {"mode": "sandbox", "request_id": "r1"}
    flights = [valid_instance, valid_instance | {"ORIGIN": "JFK", "DISTANCE": None}]
    feedback = {
        "labels": ["on_time", "severe_delay"],
        "outcomes": [{"ARR_DELAY": -11.0}, {"ARR_DELAY": 88.0}],
    }

    def summary():
        with closing(Journal(path).connect()) as db:
            return report_flight_day(db, "sandbox", valid_instance["FL_DATE"])["versions"]["7"]

    for _ in range(2):
        response = client.post("/classify", json={**batch, "instances": flights})
        assert response.json()["classifications"] == ["on_time", "moderate_delay"]
    print("1. /classify (ATL, JFK) ->", response.json()["classifications"])
    before = summary()["groups"]["all"]
    print(f"   Before /labels: {before['matched']}/{before['flights']} flights with real outcome.")
    assert before["coverage"] == 0
    app.state.journal = Journal(path)
    client.post("/labels", json={**batch, "mode": "live", **feedback})
    assert summary()["groups"]["all"]["f1_macro"] is None
    app.state.model_version = "8"
    for delivery in (1, 2):
        assert client.post("/labels", json={**batch, **feedback}).status_code == 200
        group = summary()["groups"]["all"]
        correct = sum(row[i] for i, row in enumerate(group["matrix"]))
        print(
            f"   Delivery {delivery} of /labels {feedback['labels']}: "
            f"{group['matched']}/{group['flights']} flights evaluated, {correct} correct."
        )
    result = summary()
    assert result["groups"]["all"]["matched"] == result["groups"]["all"]["flights"] == 2
    assert result["groups"]["origin/JFK"]["matrix"][2][1] == 1
    assert result["groups"]["origin/JFK"]["severe_recall"] == 0
    assert result["groups"]["origin/ATL"]["severe_recall"] is None
    assert result["imputations"] == {"DISTANCE": 1}


# ============================================================ /metrics + daily reports


@pytest.fixture
def monitoring_client(tmp_path, monkeypatch):
    """Start the API with a temporary journal and a local model for HTTP tests."""
    monkeypatch.setattr(
        main, "settings", replace(settings, monitor_db=str(tmp_path / "events.sqlite"))
    )
    registry = Mock()
    registry.get_model_version_by_alias.return_value.version = "7"
    monkeypatch.setattr(main, "MlflowClient", lambda: registry)
    monkeypatch.setattr(main.mlflow, "set_tracking_uri", lambda _: None)
    monkeypatch.setattr(main.mlflow.sklearn, "load_model", lambda _: FakeModel())
    monkeypatch.setattr(app.state, "journal", None, raising=False)
    with TestClient(app) as client:
        yield client


def test_daily_reports_on_metrics(monitoring_client, valid_instance, tmp_path):
    client = monitoring_client
    day = valid_instance["FL_DATE"]
    flights = [
        valid_instance | {"ORIGIN": origin, "CRS_DEP_TIME": 2100}
        for origin in ("ATL", "JFK", "ORD")
    ]
    batch = {"request_id": "same-id", "instances": flights * 334}  # 1002 late departures
    write_json(
        tmp_path / "distance-reference-7.json",
        {"version": "7", "late_distance_baseline": distance_baseline([100, 2000])},
    )

    def refresh(mode, flight_day):
        with closing(app.state.journal.connect()) as db:
            report = daily_snapshot(
                db, mode, flight_day, ordered=True, directory=tmp_path, trial_late_alert=True
            )
        write_json(tmp_path / "flight-days" / mode / f"{flight_day}.json", report)

    def scrape():
        response = client.get("/metrics/")
        assert response.status_code == 200
        assert "flight_api_request_seconds" in response.text
        return [
            s
            for metric in text_string_to_metric_families(response.text)
            for s in metric.samples
        ]

    def value(samples, name, mode, window="latest", **labels):
        expected = dict(mode=mode, window=window, version="7", **labels)
        for sample in samples:
            if sample.name == "flight_monitor_" + name and sample.labels == expected:
                return sample.value
        return None

    # Phase 1: no baseline yet -- PSI alert fires, f1_comparison stays None.
    assert value(scrape(), "label_coverage_ratio", "live", group="all") is None
    for mode in ("sandbox", "live"):
        assert client.post("/classify", json={**batch, "mode": mode}).is_success
    labels = {
        "request_id": "same-id",
        "labels": ["on_time", "moderate_delay", "severe_delay"] * 334,
    }
    assert client.post("/labels", json={**labels, "mode": "sandbox"}).is_success
    for mode in ("sandbox", "live"):
        refresh(mode, day)
    samples = scrape()
    assert value(samples, "label_coverage_ratio", "sandbox", group="all") == 1
    assert value(samples, "f1_macro", "sandbox", group="all") == 1
    assert value(samples, "severe_recall_ratio", "sandbox", group="origin/ORD") == 1
    assert value(samples, "label_coverage_ratio", "live", group="all") == 0
    assert value(samples, "f1_macro", "live", group="all") is None
    assert value(samples, "severe_recall_ratio", "live", group="all") is None
    assert value(samples, "distance_psi", "live") > 0
    assert value(samples, "alert_state", "live", kind="distance_drift", group="all", state="alert") == 1
    assert value(samples, "alert_state", "live", kind="performance_drop", group="all", state="missing_reference") == 1
    assert value(samples, "evaluated_flights", "live", group="all", decision="missing_reference") == 0
    assert value(samples, "f1_comparison", "live", group="all", measure="reference") is None
    assert value(samples, "input_drift_alert", "live", feature="origin") == 0
    print(
        "Same request_id: sandbox has 100% coverage and F1 of 1. "
        "Live has 0% coverage and the PSI alert is already active."
    )

    # Phase 2: use the fully labelled sandbox batch as a known baseline.
    with closing(app.state.journal.connect()) as db:
        baseline = daily_snapshot(db, "sandbox", day, True, tmp_path, False)["versions"]["7"]
    write_json(
        tmp_path / "reference-7.json",
        {
            "version": "7",
            "classes": baseline["classes"],
            "inputs": baseline["inputs"],
            "groups": baseline["groups"],
        },
    )
    for mode in ("sandbox", "live"):
        refresh(mode, day)
    samples = scrape()
    assert value(samples, "f1_comparison", "sandbox", group="all", measure="reference") == 1
    assert value(samples, "f1_comparison", "sandbox", group="all", measure="f1_drop") == 0
    assert value(samples, "f1_comparison", "sandbox", group="all", measure="f1_drop_limit") == 0.05
    assert value(samples, "evaluated_flights", "sandbox", group="all", decision="no_alert") == 1002
    assert value(samples, "f1_comparison", "live", group="origin/ATL", measure="f1_drop_limit") == 0.10
    assert value(samples, "f1_comparison", "live", group="all", measure="f1_drop") is None
    assert value(samples, "evaluated_flights", "live", group="all", decision="low_coverage") == 0

    # Phase 3: late live labels arrive the next day -- previous-day metrics update.
    tomorrow = "2025-05-16"
    assert client.post(
        "/classify",
        json={
            "mode": "live",
            "request_id": "next",
            "instances": [valid_instance | {"FL_DATE": tomorrow}],
        },
    ).is_success
    refresh("live", tomorrow)
    late_labels = {
        "request_id": "same-id",
        "mode": "live",
        "labels": ["severe_delay"] * len(batch["instances"]),
    }
    assert client.post("/labels", json=late_labels).is_success
    refresh("live", day)
    samples = scrape()
    assert value(samples, "label_coverage_ratio", "live", "previous", group="all") == 1
    assert value(samples, "severe_recall_ratio", "live", "previous", group="origin/ATL") == 0
    assert value(samples, "severe_recall_ratio", "live", "previous", group="carrier/19805") == pytest.approx(1 / 3)
    assert value(samples, "label_coverage_ratio", "live", group="all") == 0
    assert value(samples, "alert_state", "live", kind="distance_drift", group="all", state="insufficient_data") == 1
    assert value(samples, "alert_state", "live", kind="distance_drift", group="all", state="alert") is None
    assert value(samples, "f1_macro", "sandbox", group="all") == 1
    print(
        "Live labels arrived the next day: "
        "yesterday now has 100% coverage, today still at 0%."
    )