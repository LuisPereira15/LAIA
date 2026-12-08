"""Report model performance by scheduled flight date, model version, airline and origin."""
import argparse
from collections import defaultdict
from contextlib import closing
import json
import sqlite3
from pathlib import Path
from src.monitoring.profile import Profile
from src.monitoring.store import read_batch

def report_flight_day(db, mode, flight_day, ordered=True):
    """Include flights on this date across batches, regardless of label arrival time."""
    profiles = defaultdict(Profile)
    with db:
        db.execute('BEGIN')
        batches = db.execute("""
            SELECT DISTINCT round_id, identifiable, request_id FROM events
            WHERE kind='prediction' AND mode=? AND EXISTS (
                SELECT 1 FROM json_each(body, '$.rows')
                WHERE json_extract(value, '$.flight_day')=?
            )
        """, (mode, flight_day))
        for round_id, identifiable, request_id in batches:
            prediction, _, matches, _ = read_batch(
                db, mode, request_id, round_id=round_id, identifiable=identifiable, ordered=ordered)
            for position, row in enumerate(prediction['rows']):
                if row.get('flight_day') == flight_day:
                    profiles[prediction['version']].add(row, matches.get(position))
    return {'mode': mode, 'flight_day': flight_day,
            'versions': {version: profile.export() for version, profile in profiles.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', required=True, help='Existing monitoring SQLite database')
    parser.add_argument('--flight-day', required=True, help='Scheduled flight date (YYYY-MM-DD)')
    parser.add_argument('--mode', choices=['sandbox', 'live'], default='live')
    args = parser.parse_args()
    uri = Path(args.db).resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        result = report_flight_day(db, args.mode, args.flight_day)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
