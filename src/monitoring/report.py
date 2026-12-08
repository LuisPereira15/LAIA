"""Report one prediction cohort, or continuously update reports as feedback arrives."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import time
from src.monitoring.json_io import write_json
from src.monitoring.daily_report import report_flight_day
from src.monitoring.store import Journal, read_batch
from src.monitoring.alerts import compare_performance, input_alerts
from src.monitoring.profile import Profile

def report(db, mode, round_id, day, ordered=True, grace_hours=None):
    """Use a consistent read snapshot, including labels received after the prediction window."""
    db.execute('BEGIN')
    try:
        args = [mode]
        scope = 'round_id=?'
        args.append(round_id or '')
        if day:
            scope += " AND substr(received,1,10)=?"
            args.append(day)
        keys = db.execute(f"""SELECT DISTINCT identifiable,request_id FROM events
            WHERE mode=? AND kind='prediction' AND {scope}""", args)
        profiles = defaultdict(Profile)
        overdue = Counter()
        statuses = Counter()
        flight_days = set()
        for identifiable, request_id in keys:
            pred, first_seen, matches, status = read_batch(
                db, mode, request_id, round_id=round_id, identifiable=identifiable, ordered=ordered)
            if day and first_seen[:10] != day:
                continue
            rows = pred['rows']
            statuses[status] += 1
            age_hours = (datetime.now(timezone.utc) - datetime.fromisoformat(first_seen)).total_seconds() / 3600
            if grace_hours is not None and age_hours >= grace_hours and len(matches) < len(rows):
                overdue[pred['version']] += len(rows) - len(matches)
            for i, row in enumerate(rows):
                if row.get('flight_day'):
                    flight_days.add(row['flight_day'])
                profiles[pred['version']].add(row, matches.get(i))
        orphan_batches = db.execute(f"""SELECT COUNT(*) FROM (
            SELECT DISTINCT identifiable,request_id FROM events AS l
            WHERE mode=? AND kind='labels' AND {scope}
            AND NOT EXISTS (SELECT 1 FROM events AS p WHERE p.mode=l.mode AND p.round_id=l.round_id
                AND p.identifiable=l.identifiable AND p.request_id=l.request_id AND p.kind='prediction'))""", args).fetchone()[0]
        return {'mode': mode, 'round': round_id, 'day_utc': day, 'orphan_label_batches': orphan_batches,
                'overdue_unmatched': dict(overdue),
                'batch_status': dict(statuses), 'flight_days': sorted(flight_days),
                'versions': {v: p.export() for v, p in profiles.items()}}
    finally:
        db.rollback()


def attach_references(result, directory):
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
        if result.get('overdue_unmatched', {}).get(version):
            current['alerts'].append({'kind': 'labels_overdue', 'flights': result['overdue_unmatched'][version]})


def daily_snapshot(db, mode, flight_day, ordered, directory, trial_late_alert):
    """Use the same daily report for on-demand and scheduled runs."""
    result = report_flight_day(db, mode, flight_day, ordered,
                               reference_dir=directory if trial_late_alert else None,
                               trial_late_alert=trial_late_alert)
    attach_references(result, directory)
    return result


def watch(journal, directory, ordered, interval, grace_hours=None, *, trial_late_alert=False):
    """Refresh changed cohorts; a newly installed baseline also invalidates cached reports."""
    previous = {}
    retry_after = {}
    active_distance_alerts = set()
    while True:
        try:
            baselines = tuple(sorted(
                (path.name, path.stat().st_mtime_ns)
                for pattern in ('reference-*.json', 'distance-reference-*.json')
                for path in directory.glob(pattern)
            ))
            with closing(journal.connect()) as db:
                changed_days = set()
                cohorts = db.execute("""WITH batches AS (
                    SELECT mode,round_id,identifiable,request_id,MAX(rowid) AS last_event,
                        MIN(CASE WHEN kind='prediction' THEN received END) AS first_prediction
                    FROM events GROUP BY mode,round_id,identifiable,request_id)
                    SELECT mode,round_id,day,MAX(last_event) FROM (
                        SELECT mode,round_id,CASE WHEN round_id='' THEN substr(first_prediction,1,10) END AS day,
                            last_event FROM batches WHERE first_prediction IS NOT NULL
                        UNION ALL
                        SELECT e.mode,e.round_id,CASE WHEN e.round_id='' THEN substr(e.received,1,10) END,
                            b.last_event FROM events e JOIN batches b USING(mode,round_id,identifiable,request_id)
                            WHERE e.kind='labels'
                    ) GROUP BY mode,round_id,day""")
                for mode, rid, day, n in cohorts.fetchall():
                    key = (mode, rid, day)
                    token = (n, baselines, ordered)
                    if previous.get(key) == token:
                        continue
                    result = report(db, mode, rid or None, day, ordered, grace_hours)
                    for version in result['versions']:
                        path = directory / f'reference-{version}.json'
                        if not path.exists() and os.getenv('MLFLOW_TRACKING_URI') and time.monotonic() >= retry_after.get(version, 0):
                            try:
                                import mlflow
                                name = os.environ['MLFLOW_MODEL_NAME']
                                model = mlflow.MlflowClient().get_model_version(name, version)
                                ref = mlflow.artifacts.load_dict(f'runs:/{model.run_id}/monitoring/reference.json')
                                if str(ref['version']) != version or ref['run_id'] != model.run_id:
                                    raise ValueError('Reference belongs to a different model version')
                                write_json(path, ref)
                            except Exception as exc:
                                logging.warning('Reference for version %s unavailable: %s', version, exc)
                                retry_after[version] = time.monotonic() + 300
                    attach_references(result, directory)
                    filename = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]
                    write_json(directory / 'reports' / f'{filename}.json', result)
                    changed_days.update((mode, day) for day in result['flight_days'])
                    for version, data in result['versions'].items():
                        logging.info('cohort=%s version=%s alerts=%s', key, version, data.get('alerts'))
                    complete = not any(state != 'matched' for state in result['batch_status'])
                    if all(data['reference_available'] for data in result['versions'].values()) and (grace_hours is None or complete):
                        previous[key] = token
                for mode, flight_day in sorted(changed_days):
                    # The API also accepts arbitrary mode strings. Keep paths predictable.
                    if mode in ('sandbox', 'live'):
                        daily = daily_snapshot(db, mode, flight_day, ordered, directory, trial_late_alert)
                        write_json(directory / 'flight-days' / mode / f'{flight_day}.json', daily)
                        for version, data in daily['versions'].items():
                            drift = data.get('distance_drift', {})
                            key = (mode, flight_day, version)
                            if drift.get('alert_status') != 'alert':
                                active_distance_alerts.discard(key)
                            elif key not in active_distance_alerts:
                                logging.warning('Distance drift mode=%s flight_day=%s version=%s PSI=%.4f (%s flights)',
                                                mode, flight_day, version, drift['psi'], drift['valid_flights'])
                                active_distance_alerts.add(key)
        except Exception:
            previous.clear()
            logging.exception('Report refresh failed; retrying next interval')
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', default=os.environ.get('MONITOR_DB'), required=not os.environ.get('MONITOR_DB'))
    parser.add_argument('--directory', type=Path)
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument('--round')
    selector.add_argument('--day', help='UTC prediction date for batches without round_id')
    selector.add_argument('--flight-day', help='Scheduled flight date (YYYY-MM-DD), across all batches')
    selector.add_argument('--watch', action='store_true')
    parser.add_argument('--mode', default='live')
    parser.add_argument('--trial-late-alert', action='store_true',
                        help='Include the experimental late-departure alert in daily reports')
    parser.add_argument('--label-grace-hours', type=float, default=os.getenv('MONITOR_LABEL_GRACE_HOURS') or None)
    parser.add_argument('--ordered', action='store_true',
                        default=os.getenv('MONITOR_ORDERED_LABELS', '1') == '1')
    args = parser.parse_args()
    if args.trial_late_alert and not (args.watch or args.flight_day):
        parser.error('--trial-late-alert requires --watch or --flight-day')
    journal = Journal(args.db)
    directory = args.directory or Path(args.db).parent
    if args.watch:
        logging.basicConfig(level=logging.INFO)
        trial_late_alert = args.trial_late_alert or os.getenv('MONITOR_TRIAL_LATE_ALERT') == '1'
        watch(journal, directory, args.ordered, 60, args.label_grace_hours,
              trial_late_alert=trial_late_alert)
    else:
        with closing(journal.connect()) as db:
            if args.flight_day:
                result = daily_snapshot(db, args.mode, args.flight_day, args.ordered, directory, args.trial_late_alert)
            else:
                result = report(db, args.mode, args.round, args.day, args.ordered, args.label_grace_hours)
                attach_references(result, directory)
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
