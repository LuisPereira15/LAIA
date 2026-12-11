"""Expose the worker's daily JSON reports through the existing API metrics endpoint."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from prometheus_client.core import GaugeMetricFamily

METRIC_PREFIX = 'flight_monitor_'


class DailyReportCollector:
    def __init__(self, directory: Path):
        self.directory = directory

    def describe(self):
        """Declare the series and labels without opening any reports at API startup."""
        window_labels = ['mode', 'window']
        version_labels = [*window_labels, 'version']
        group_labels = [*version_labels, 'group']
        definitions = (
            ('flight_day_timestamp_seconds', 'Scheduled flight day at midnight UTC', window_labels),
            ('label_coverage_ratio', 'Fraction of flights with matched labels', group_labels),
            ('f1_macro', 'Macro F1 on matched flights', group_labels),
            ('severe_recall_ratio', 'Recall on actual severe delays', group_labels),
            ('distance_psi', 'Distance PSI for scheduled departures 20:45-23:59', version_labels),
            ('alert_state', 'One for the reported performance or PSI alert state',
             [*version_labels, 'kind', 'group', 'state']),
            ('input_drift_alert', 'One if the daily report emitted an input drift alert for this feature',
             [*version_labels, 'feature']),
            ('f1_comparison', 'Historical F1, absolute drop or alert limit in F1 points',
             [*group_labels, 'measure']),
            ('evaluated_flights', 'Flights with matched labels and the reported F1 decision',
             [*group_labels, 'decision']),
        )
        return tuple(
            GaugeMetricFamily(METRIC_PREFIX + name, help_text, labels=labels)
            for name, help_text, labels in definitions
        )

    def reports(self):
        for mode in ('sandbox', 'live'):
            # Use the flight dates in the filenames to assign windows.
            report_paths = sorted((self.directory / mode).glob('????-??-??.json'), reverse=True)
            for window, path in zip(('latest', 'previous'), report_paths):
                try:
                    report = json.loads(path.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    logging.getLogger(__name__).exception('Cannot read monitoring report %s', path)
                    continue
                yield mode, window, report

    def collect(self):
        """Fill fresh gauges on each scrape so revised or missing values are reflected."""
        families = self.describe()
        gauges = {family.name.removeprefix(METRIC_PREFIX): family for family in families}
        for mode, window, report in self.reports():
            window_labels = [mode, window]
            flight_day = datetime.fromisoformat(report['flight_day']).replace(tzinfo=timezone.utc)
            gauges['flight_day_timestamp_seconds'].add_metric(window_labels, flight_day.timestamp())
            for version, version_report in report['versions'].items():
                _add_version_metrics(gauges, [*window_labels, version], version_report)
        return families


def _add_version_metrics(gauges, version_labels, version_report):
    for group, values in version_report['groups'].items():
        group_labels = [*version_labels, group]
        gauges['label_coverage_ratio'].add_metric(group_labels, values['coverage'])
        f1_macro = values['f1_macro']
        if f1_macro is not None:
            gauges['f1_macro'].add_metric(group_labels, f1_macro)
        severe_recall = values['severe_recall']
        if severe_recall is not None:
            gauges['severe_recall_ratio'].add_metric(group_labels, severe_recall)

    for group, comparison in version_report.get('performance', {}).items():
        group_labels = [*version_labels, group]
        status = comparison['status']
        gauges['alert_state'].add_metric([*version_labels, 'performance_drop', group, status], 1)
        for measure in ('reference', 'f1_drop', 'f1_drop_limit'):
            value = comparison.get(measure)
            if value is not None:
                gauges['f1_comparison'].add_metric([*group_labels, measure], value)
        matched_flights = comparison.get('matched')
        if matched_flights is not None:
            decision = comparison.get('reason') or status
            gauges['evaluated_flights'].add_metric([*group_labels, decision], matched_flights)

    drift = version_report.get('distance_drift', {})
    psi = drift.get('psi')
    if psi is not None:
        gauges['distance_psi'].add_metric(version_labels, psi)
    distance_status = drift.get('alert_status', 'not_evaluated')
    gauges['alert_state'].add_metric([*version_labels, 'distance_drift', 'all', distance_status], 1)

    alerted_features = {
        alert['feature']
        for alert in version_report.get('alerts', [])
        if alert['kind'] == 'input_drift'
    }
    for feature in version_report['inputs']:
        gauges['input_drift_alert'].add_metric([*version_labels, feature], int(feature in alerted_features))
