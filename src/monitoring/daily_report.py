"""Report model performance by scheduled flight date, model version, airline and origin."""
import argparse
from collections import defaultdict
from contextlib import closing
import json
import sqlite3
from pathlib import Path
from src.monitoring.drift import LATE_DEPARTURE_END, LATE_DEPARTURE_START, distance_psi, late_distance_alert
from src.monitoring.profile import Profile
from src.monitoring.store import read_batch

def load_distance_reference(directory, version):
    """Accept an input-only export or the complete monitoring reference."""
    for filename in (f'distance-reference-{version}.json', f'reference-{version}.json'):
        path = directory / filename
        if path.is_file():
            reference = json.loads(path.read_text(encoding='utf-8'))
            if str(reference.get('version')) != version:
                raise ValueError(f'Incompatible reference: {path}')
            return reference
    return {}


def report_flight_day(db, mode, flight_day, ordered=True, reference_dir=None, *, trial_late_alert=False):
    """Include flights on this date across batches, regardless of label arrival time."""
    profiles = defaultdict(Profile)
    distances = defaultdict(list)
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
            version = prediction['version']
            for position, row in enumerate(prediction['rows']):
                if row.get('flight_day') != flight_day:
                    continue
                profiles[version].add(row, matches.get(position))
                miles = row.get('distance_miles')
                if reference_dir is None or miles is None:
                    continue
                if trial_late_alert:
                    departure = row.get('departure_hhmm')
                    if departure is None or not LATE_DEPARTURE_START <= departure <= LATE_DEPARTURE_END:
                        continue
                distances[version].append(miles)
    versions = {version: profile.export() for version, profile in profiles.items()}
    if reference_dir is not None:
        for version, summary in versions.items():
            reference = load_distance_reference(reference_dir, version)
            if trial_late_alert:
                drift = late_distance_alert(distances[version], reference.get('late_distance_baseline'))
            else:
                drift = distance_psi(distances[version], reference.get('distance_baseline'))
            summary['distance_drift'] = drift
    return {'mode': mode, 'flight_day': flight_day,
            'versions': versions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', required=True, help='Existing monitoring SQLite database')
    parser.add_argument('--flight-day', required=True, help='Scheduled flight date (YYYY-MM-DD)')
    parser.add_argument('--mode', choices=['sandbox', 'live'], default='live')
    parser.add_argument('--reference-dir', type=Path, help='Directory containing the reference for each model version')
    parser.add_argument('--trial-late-alert', action='store_true',
                        help='Evaluate the experimental distance alert for departures from 20:45 to 23:59')
    args = parser.parse_args()
    if args.trial_late_alert and args.reference_dir is None:
        parser.error('--trial-late-alert requires --reference-dir')
    uri = Path(args.db).resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        result = report_flight_day(db, args.mode, args.flight_day, reference_dir=args.reference_dir,
                                   trial_late_alert=args.trial_late_alert)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
