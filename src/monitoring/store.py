"""Transactional event journal. Predictions are immutable and labels may arrive later."""
import hashlib
import json
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from src.monitoring.matching import reconcile


def event_digest(kind, body, payload):
    if kind == 'prediction' and 'inputs_sha256' in body:
        # The input hash covers the original distance and departure time.
        # Keep the same identity as rows saved before these fields were added.
        rows = [{key: value for key, value in row.items()
            if key not in ('distance_miles', 'departure_hhmm', 'raw')}  # <-- add 'raw'
        for row in body['rows']]
        payload = json.dumps({**body, 'rows': rows}, separators=(',', ':'), sort_keys=True, ensure_ascii=False)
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
        payload = json.dumps(body, separators=(',', ':'), sort_keys=True, ensure_ascii=False)
        digest = event_digest(kind, body, payload)
        received = datetime.now(timezone.utc).isoformat()
        round_id = getattr(request, 'round_id', None)
        # Without a request ID we can track the event, but cannot pair it safely.
        request_id = request.request_id or uuid.uuid4().hex
        with closing(self.connect()) as db, db:
            db.execute("""INSERT INTO events
                (mode, round_id, request_id, identifiable, kind, digest, received, body)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING""", (
                request.mode or 'unknown', str(round_id) if round_id is not None else '',
                request_id, bool(request.request_id), kind, digest, received, payload))


def read_batch(db, mode, request_id, *, round_id=None, identifiable=True, ordered=True):
    """Read a stored prediction and match only feedback from the same request."""
    events = db.execute("""
        SELECT kind, body, received FROM events
        WHERE mode=? AND round_id=? AND identifiable=? AND request_id=?
        ORDER BY received, digest
    """, (mode, str(round_id) if round_id is not None else '', identifiable, request_id))
    predictions = []
    deliveries = []
    for kind, body, received in events:
        if kind == 'prediction':
            predictions.append((json.loads(body), received))
        elif kind == 'labels':
            deliveries.append(json.loads(body))

    if not predictions:
        raise LookupError(f'No stored prediction for {request_id}')
    prediction, received = predictions[0]
    if len(predictions) > 1:
        return prediction, received, {}, 'conflicting_predictions'
    if not identifiable:
        return prediction, received, {}, 'missing_request_id'
    matches, status = reconcile(prediction['rows'], deliveries, ordered)
    return prediction, received, matches, status
