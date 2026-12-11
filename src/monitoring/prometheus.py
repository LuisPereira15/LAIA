"""Expose the worker's daily JSON reports through the existing API metrics endpoint."""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from prometheus_client.core import GaugeMetricFamily


class DailyReportCollector:
    def __init__(self, directory: Path):
        self.directory = directory

    def describe(self):
        """Declare the series and labels without opening any reports at API startup."""
        window = ['mode', 'window']
        model = [*window, 'version']
        group = [*model, 'group']
        return (
            GaugeMetricFamily('flight_monitor_flight_day_timestamp_seconds', 'Scheduled flight day at midnight UTC', labels=window),
            GaugeMetricFamily('flight_monitor_label_coverage_ratio', 'Fraction of flights with matched labels', labels=group),
            GaugeMetricFamily('flight_monitor_f1_macro', 'Macro F1 on matched flights', labels=group),
            GaugeMetricFamily('flight_monitor_severe_recall_ratio', 'Recall on actual severe delays', labels=group),
            GaugeMetricFamily('flight_monitor_distance_psi', 'Distance PSI for scheduled departures 20:45-23:59', labels=model),
            GaugeMetricFamily('flight_monitor_alert_state', 'One for the reported performance or PSI alert state',
                              labels=[*model, 'kind', 'group', 'state']),
            GaugeMetricFamily('flight_monitor_input_drift_alert', 'One if the daily report emitted an input drift alert for this feature',
                              labels=[*model, 'feature']),
            GaugeMetricFamily('flight_monitor_f1_comparison', 'Historical F1, absolute drop or alert limit in F1 points',
                              labels=[*group, 'measure']),
            GaugeMetricFamily('flight_monitor_evaluated_flights', 'Flights with matched labels and the reported F1 decision',
                              labels=[*group, 'decision']),
        )

    def reports(self):
        for mode in ('sandbox', 'live'):
            # ISO dates sort chronologically even if yesterday's labels arrived today.
            paths = sorted((self.directory / mode).glob('????-??-??.json'), reverse=True)
            for window, path in zip(('latest', 'previous'), paths):
                try:
                    report = json.loads(path.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    logging.getLogger(__name__).exception('Cannot read monitoring report %s', path)
                    continue
                yield mode, window, report

    def collect(self):
        """Fill fresh gauges on each scrape so revised or missing values are reflected."""
        families = self.describe()
        flight_day, coverage, f1, recall, psi, alert_state, input_alert, comparison, evaluated = families
        for mode, window, report in self.reports():
            day = datetime.fromisoformat(report['flight_day']).replace(tzinfo=timezone.utc)
            flight_day.add_metric([mode, window], day.timestamp())
            for version, data in report['versions'].items():
                model = [mode, window, version]
                for group, values in data['groups'].items():
                    labels = [*model, group]
                    coverage.add_metric(labels, values['coverage'])
                    if values['f1_macro'] is not None:
                        f1.add_metric(labels, values['f1_macro'])
                    if values['severe_recall'] is not None:
                        recall.add_metric(labels, values['severe_recall'])
                for group, check in data.get('performance', {}).items():
                    alert_state.add_metric([*model, 'performance_drop', group, check['status']], 1)
                    for measure in ('reference', 'f1_drop', 'f1_drop_limit'):
                        if check.get(measure) is not None:
                            comparison.add_metric([*model, group, measure], check[measure])
                    if check.get('matched') is not None:
                        decision = check.get('reason') or check['status']
                        evaluated.add_metric([*model, group, decision], check['matched'])

                drift = data.get('distance_drift', {})
                if drift.get('psi') is not None:
                    psi.add_metric(model, drift['psi'])
                alert_state.add_metric([*model, 'distance_drift', 'all', drift.get('alert_status', 'not_evaluated')], 1)

                alerted_features = {a['feature'] for a in data.get('alerts', []) if a['kind'] == 'input_drift'}
                for feature in data['inputs']:
                    input_alert.add_metric([*model, feature], int(feature in alerted_features))
        return families
