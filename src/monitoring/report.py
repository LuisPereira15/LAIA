"""Report one prediction cohort, or continuously update reports as feedback arrives."""

import argparse
import hashlib
import json
import logging
import os
import time
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from src.monitoring.alerts import compare_performance, input_alerts
from src.monitoring.daily_report import report_flight_day
from src.monitoring.json_io import write_json
from src.monitoring.profile import Profile
from src.monitoring.store import Journal, read_batch

REFERENCE_RETRY_SECONDS = 300


def report(db, mode, round_id, day, ordered=True, grace_hours=None):
    """Use a consistent read snapshot, including labels received after the prediction window."""
    db.execute('BEGIN')
    try:
        query_params = [mode, round_id or '']
        window_filter = 'round_id = ?'
        if day:
            window_filter += ' AND substr(received, 1, 10) = ?'
            query_params.append(day)
        batches = db.execute(f"""
            SELECT DISTINCT identifiable, request_id
            FROM events
            WHERE mode = ? AND kind = 'prediction' AND {window_filter}
        """, query_params)
        profiles = defaultdict(Profile)
        overdue_by_version = Counter()
        batch_status = Counter()
        flight_days = set()
        for identifiable, request_id in batches:
            prediction, first_seen, matches, status = read_batch(
                db, mode, request_id, round_id=round_id, identifiable=identifiable, ordered=ordered,
            )
            if day and first_seen[:10] != day:
                continue
            rows = prediction['rows']
            batch_status[status] += 1
            age = datetime.now(timezone.utc) - datetime.fromisoformat(first_seen)
            age_hours = age.total_seconds() / 3600
            unmatched_flights = len(rows) - len(matches)
            if grace_hours is not None and age_hours >= grace_hours and unmatched_flights > 0:
                overdue_by_version[prediction['version']] += unmatched_flights
            for position, row in enumerate(rows):
                flight_day = row.get('flight_day')
                if flight_day:
                    flight_days.add(flight_day)
                profiles[prediction['version']].add(row, matches.get(position))
        orphan_batches, = db.execute(f"""
            SELECT COUNT(*) FROM (
                SELECT DISTINCT identifiable, request_id
                FROM events AS labels
                WHERE mode = ? AND kind = 'labels' AND {window_filter}
                  AND NOT EXISTS (
                      SELECT 1 FROM events AS predictions
                      WHERE predictions.mode = labels.mode
                        AND predictions.round_id = labels.round_id
                        AND predictions.identifiable = labels.identifiable
                        AND predictions.request_id = labels.request_id
                        AND predictions.kind = 'prediction'
                  )
            )
        """, query_params).fetchone()
        return {
            'mode': mode,
            'round': round_id,
            'day_utc': day,
            'orphan_label_batches': orphan_batches,
            'overdue_unmatched': dict(overdue_by_version),
            'batch_status': dict(batch_status),
            'flight_days': sorted(flight_days),
            'versions': {version: profile.export() for version, profile in profiles.items()},
        }
    finally:
        db.rollback()


def attach_references(result, directory):
    """Compare each model version with its reference and attach the alerts."""
    for version, current in result['versions'].items():
        path = directory / f'reference-{version}.json'
        current['reference_available'] = path.exists()
        current['alerts'] = []
        historical_groups = {}
        if path.exists():
            reference = json.loads(path.read_text(encoding='utf-8'))
            if str(reference['version']) != version or list(current['classes']) != reference['classes']:
                raise ValueError(f'Incompatible reference: {path}')
            current['reference_source'] = reference.get('source', {'performance_model': 'legacy_unspecified'})
            current['alerts'] = input_alerts(current, reference)
            historical_groups = reference['groups']
        current['performance'] = compare_performance(current['groups'], historical_groups)
        current['alerts'].extend(
            {'kind': 'performance_drop', 'group': group, **comparison}
            for group, comparison in current['performance'].items()
            if comparison['status'] == 'alert'
        )
        drift = current.get('distance_drift')
        if drift and drift.get('alert_status') == 'alert':
            current['alerts'].append({
                'kind': 'distance_drift',
                'feature': 'distance_miles',
                'window': drift['window'],
                'psi': drift['psi'],
                'psi_limit': drift['psi_limit'],
                'flights': drift['valid_flights'],
            })
        overdue_flights = result.get('overdue_unmatched', {}).get(version)
        if overdue_flights:
            current['alerts'].append({'kind': 'labels_overdue', 'flights': overdue_flights})


def daily_snapshot(db, mode, flight_day, ordered, directory, trial_late_alert):
    """Use the same daily report for on-demand and scheduled runs."""
    result = report_flight_day(
        db, mode, flight_day, ordered,
        reference_dir=directory if trial_late_alert else None,
        trial_late_alert=trial_late_alert,
    )
    attach_references(result, directory)
    return result


def _cohort_updates(db):
    """Find each round or receipt day and its latest prediction or label event."""
    return db.execute("""
        WITH batches AS (
            SELECT mode, round_id, identifiable, request_id, MAX(rowid) AS last_event,
                MIN(CASE WHEN kind = 'prediction' THEN received END) AS first_prediction
            FROM events
            GROUP BY mode, round_id, identifiable, request_id
        )
        SELECT mode, round_id, day, MAX(last_event) FROM (
            SELECT mode, round_id,
                CASE WHEN round_id = '' THEN substr(first_prediction, 1, 10) END AS day,
                last_event
            FROM batches
            WHERE first_prediction IS NOT NULL
            UNION ALL
            SELECT e.mode, e.round_id,
                CASE WHEN e.round_id = '' THEN substr(e.received, 1, 10) END AS day,
                b.last_event
            FROM events AS e JOIN batches AS b USING (mode, round_id, identifiable, request_id)
            WHERE e.kind = 'labels'
        )
        GROUP BY mode, round_id, day
    """).fetchall()


def _fetch_missing_reference(directory, version, retry_after):
    """Try MLflow for a missing reference when the retry delay has elapsed."""
    path = directory / f'reference-{version}.json'
    if path.exists() or not os.getenv('MLFLOW_TRACKING_URI'):
        return
    if time.monotonic() < retry_after.get(version, 0):
        return

    try:
        import mlflow

        model_name = os.environ['MLFLOW_MODEL_NAME']
        model = mlflow.MlflowClient().get_model_version(model_name, version)
        reference = mlflow.artifacts.load_dict(f'runs:/{model.run_id}/monitoring/reference.json')
        if str(reference['version']) != version or reference['run_id'] != model.run_id:
            raise ValueError('Reference belongs to a different model version')
        write_json(path, reference)
    except Exception as exc:
        logging.warning('Reference for version %s unavailable: %s', version, exc)
        retry_after[version] = time.monotonic() + REFERENCE_RETRY_SECONDS


def _write_daily_reports(
    db, directory, changed_days, ordered, active_distance_alerts, *, trial_late_alert,
):
    """Write daily reports and log when a distance alert first becomes active."""
    for mode, flight_day in sorted(changed_days):
        # The API also accepts arbitrary mode strings. Keep paths predictable.
        if mode not in ('sandbox', 'live'):
            continue
        daily = daily_snapshot(db, mode, flight_day, ordered, directory, trial_late_alert)
        write_json(directory / 'flight-days' / mode / f'{flight_day}.json', daily)
        for version, data in daily['versions'].items():
            drift = data.get('distance_drift', {})
            alert_key = (mode, flight_day, version)
            if drift.get('alert_status') != 'alert':
                active_distance_alerts.discard(alert_key)
            elif alert_key not in active_distance_alerts:
                logging.warning(
                    'Distance drift mode=%s flight_day=%s version=%s PSI=%.4f (%s flights)',
                    mode, flight_day, version, drift['psi'], drift['valid_flights'],
                )
                active_distance_alerts.add(alert_key)


def watch(journal, directory, ordered, interval, grace_hours=None, *, trial_late_alert=False):
    """Refresh changed reports as events arrive or reference files change."""
    cached_cohorts = {}
    retry_after = {}
    active_distance_alerts = set()
    while True:
        try:
            reference_mtimes = tuple(sorted(
                (path.name, path.stat().st_mtime_ns)
                for pattern in ('reference-*.json', 'distance-reference-*.json')
                for path in directory.glob(pattern)
            ))
            with closing(journal.connect()) as db:
                changed_days = set()
                for mode, round_id, day, last_event in _cohort_updates(db):
                    cohort = (mode, round_id, day)
                    token = (last_event, reference_mtimes, ordered)
                    if cached_cohorts.get(cohort) == token:
                        continue
                    result = report(db, mode, round_id or None, day, ordered, grace_hours)
                    for version in result['versions']:
                        _fetch_missing_reference(directory, version, retry_after)
                    attach_references(result, directory)
                    filename = hashlib.sha256(json.dumps(cohort).encode()).hexdigest()[:20]
                    write_json(directory / 'reports' / f'{filename}.json', result)
                    changed_days.update((mode, flight_day) for flight_day in result['flight_days'])
                    for version, data in result['versions'].items():
                        logging.info('cohort=%s version=%s alerts=%s', cohort, version, data.get('alerts'))

                    all_batches_matched = all(status == 'matched' for status in result['batch_status'])
                    references_ready = all(data['reference_available'] for data in result['versions'].values())
                    if references_ready and (grace_hours is None or all_batches_matched):
                        cached_cohorts[cohort] = token

                _write_daily_reports(
                    db, directory, changed_days, ordered, active_distance_alerts,
                    trial_late_alert=trial_late_alert,
                )
        except Exception:
            cached_cohorts.clear()
            logging.exception('Report refresh failed; retrying next interval')
        time.sleep(interval)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', default=os.environ.get('MONITOR_DB'), required=not os.environ.get('MONITOR_DB'))
    parser.add_argument('--directory', type=Path)
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument('--round')
    selector.add_argument('--day', help='UTC prediction date for batches without round_id')
    selector.add_argument('--flight-day', help='Scheduled flight date (YYYY-MM-DD), across all batches')
    selector.add_argument('--watch', action='store_true')
    parser.add_argument('--mode', default='live')
    parser.add_argument(
        '--trial-late-alert', action='store_true',
        help='Include the experimental late-departure alert in daily reports',
    )
    parser.add_argument('--label-grace-hours', type=float, default=os.getenv('MONITOR_LABEL_GRACE_HOURS') or None)
    parser.add_argument(
        '--ordered', action='store_true', default=os.getenv('MONITOR_ORDERED_LABELS', '1') == '1',
    )
    args = parser.parse_args()
    if args.trial_late_alert and not (args.watch or args.flight_day):
        parser.error('--trial-late-alert requires --watch or --flight-day')
    journal = Journal(args.db)
    directory = args.directory or Path(args.db).parent
    if args.watch:
        logging.basicConfig(level=logging.INFO)
        trial_late_alert = args.trial_late_alert or os.getenv('MONITOR_TRIAL_LATE_ALERT') == '1'
        watch(
            journal, directory, args.ordered, 60, args.label_grace_hours,
            trial_late_alert=trial_late_alert,
        )
        return

    with closing(journal.connect()) as db:
        if args.flight_day:
            result = daily_snapshot(
                db, args.mode, args.flight_day, args.ordered, directory, args.trial_late_alert,
            )
        else:
            result = report(db, args.mode, args.round, args.day, args.ordered, args.label_grace_hours)
            attach_references(result, directory)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
