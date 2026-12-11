"""Transactional event journal. Predictions are immutable and labels may arrive later."""

import hashlib
import json
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from src.monitoring.matching import reconcile


def _serialize_event(body):
    return json.dumps(body, separators=(',', ':'), sort_keys=True, ensure_ascii=False)


def _stored_round_id(round_id):
    return '' if round_id is None else str(round_id)


def event_digest(kind, body, payload):
    """Hash the event fields used to recognise a retry."""
    if kind == 'prediction' and 'inputs_sha256' in body:
        # The input hash covers the raw flight fields. Skip the fields added
        # later so retries still match older journal entries.
        excluded_fields = ('distance_miles', 'departure_hhmm', 'raw')
        digest_rows = [
            {key: value for key, value in row.items() if key not in excluded_fields}
            for row in body['rows']
        ]
        payload = _serialize_event({**body, 'rows': digest_rows})
    return hashlib.sha256(payload.encode()).hexdigest()


class Journal:
    """Store predictions and feedback separately so either may arrive first."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS events (
                    mode TEXT NOT NULL, round_id TEXT NOT NULL, request_id TEXT NOT NULL,
                    identifiable INTEGER NOT NULL, kind TEXT NOT NULL, digest TEXT NOT NULL,
                    received TEXT NOT NULL, body TEXT NOT NULL,
                    PRIMARY KEY (mode, round_id, identifiable, request_id, kind, digest)
                );
                CREATE INDEX IF NOT EXISTS by_window ON events(mode, kind, received);
            """)

    def connect(self):
        return sqlite3.connect(self.path, timeout=5)

    def append(self, kind, request, body):
        """Identical retries share a digest. Different deliveries are kept."""
        payload = _serialize_event(body)
        digest = event_digest(kind, body, payload)
        received = datetime.now(timezone.utc).isoformat()
        round_id = getattr(request, 'round_id', None)
        # A generated ID lets us store the event. Matching needs a supplied ID.
        request_id = request.request_id
        stored_request_id = request_id or uuid.uuid4().hex
        with closing(self.connect()) as db, db:
            db.execute("""
                INSERT INTO events
                (mode, round_id, request_id, identifiable, kind, digest, received, body)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT DO NOTHING
            """, (
                request.mode or 'unknown',
                _stored_round_id(round_id),
                stored_request_id,
                bool(request_id),
                kind,
                digest,
                received,
                payload,
            ))


def read_batch(db, mode, request_id, *, round_id=None, identifiable=True, ordered=True):
    """Read a stored prediction and match only feedback from the same request."""
    events = db.execute("""
        SELECT kind, body, received FROM events
        WHERE mode = ? AND round_id = ? AND identifiable = ? AND request_id = ?
        ORDER BY received, digest
    """, (mode, _stored_round_id(round_id), identifiable, request_id))
    predictions = []
    label_deliveries = []
    for kind, body, received in events:
        if kind == 'prediction':
            predictions.append((json.loads(body), received))
        elif kind == 'labels':
            label_deliveries.append(json.loads(body))

    if not predictions:
        raise LookupError(f'No stored prediction for {request_id}')
    prediction, first_received = predictions[0]
    if len(predictions) > 1:
        return prediction, first_received, {}, 'conflicting_predictions'
    if not identifiable:
        return prediction, first_received, {}, 'missing_request_id'
    matches, status = reconcile(prediction['rows'], label_deliveries, ordered)
    return prediction, first_received, matches, status
