import json
from contextlib import closing
from types import SimpleNamespace

import pytest

from src.monitoring.alerts import compare_performance, input_alerts
from src.monitoring.drift import distance_baseline
from src.monitoring.flights import input_groups
from src.monitoring.json_io import write_json
from src.monitoring.matching import CLASSES
from src.monitoring.profile import Profile
from src.monitoring.report import daily_snapshot, report, watch
from src.monitoring.store import Journal


def test_labels_before_prediction_and_conflicting_replay(tmp_path):
    journal = Journal(tmp_path / 'events.sqlite')
    request = SimpleNamespace(mode='live', request_id='r', round_id=1)
    journal.append('labels', request, {'labels': ['on_time']})
    row = {**input_groups('JFK', 7, 100), 'id': None, 'prediction': 'on_time'}
    prediction = {'rows': [row], 'version': '2'}
    journal.append('prediction', request, prediction)

    round_id = str(request.round_id)
    with closing(journal.connect()) as db:
        before_replay = report(db, request.mode, round_id, day=None, ordered=True)
        assert before_replay['batch_status'] == {'matched': 1}

        journal.append('prediction', request, {**prediction, 'version': '3'})
        after_replay = report(db, request.mode, round_id, day=None, ordered=True)
        assert after_replay['batch_status'] == {'conflicting_predictions': 1}
        assert after_replay['versions']['2']['groups']['all']['coverage'] == 0


def test_performance_drop_and_recovery_by_group(tmp_path):
    journal = Journal(tmp_path / 'events.sqlite')
    mode = 'sandbox'
    version = '15'
    normal_day = '2024-02-01'
    degraded_day = '2024-02-02'
    recovery_day = '2024-02-03'

    historical = Profile()
    normal_rows = []
    degraded_rows = []
    true_labels = []
    for index in range(15_000):
        class_index = index % 3
        truth = CLASSES[class_index]
        affected_flight = index < 300
        origin, carrier = ('JFK', 7) if affected_flight else ('ATL', 8)
        groups = input_groups(origin, carrier, 900)
        normal = {**groups, 'id': None, 'prediction': truth}
        degraded = {**normal, 'prediction': CLASSES[(class_index + 1) % 3]} if affected_flight else normal
        historical.add(normal, truth)
        normal_rows.append(normal)
        degraded_rows.append(degraded)
        true_labels.append(truth)

    write_json(tmp_path / f'distance-reference-{version}.json', {
        'version': version, 'late_distance_baseline': distance_baseline([100, 300]),
    })

    def snapshot_for_day(day):
        with closing(journal.connect()) as db:
            snapshot = daily_snapshot(
                db, mode, day, ordered=True, directory=tmp_path, trial_late_alert=False,
            )
        return snapshot['versions'][version]

    def record_predictions(day, rows):
        request = SimpleNamespace(mode=mode, request_id=day)
        journal.append('prediction', request, {
            'version': version,
            'rows': [dict(row, flight_day=day) for row in rows],
        })
        return request

    normal_request = record_predictions(normal_day, normal_rows)
    journal.append('labels', normal_request, {'labels': true_labels})
    assert snapshot_for_day(normal_day)['performance']['all']['status'] == 'missing_reference'
    write_json(tmp_path / f'reference-{version}.json', {**historical.export(), 'version': version})
    assert snapshot_for_day(normal_day)['alerts'] == []

    degraded_request = record_predictions(degraded_day, degraded_rows)
    before_labels = snapshot_for_day(degraded_day)
    assert before_labels['alerts'] == []
    assert before_labels['performance']['origin/JFK']['reason'] == 'low_coverage'
    print('Antes das labels: dados insuficientes para avaliar JFK.')

    journal.append('labels', degraded_request, {'labels': true_labels})
    degraded_snapshot = snapshot_for_day(degraded_day)
    comparisons = degraded_snapshot['performance']
    assert comparisons['all']['current'] == 0.98
    assert comparisons['all']['status'] == 'no_alert'
    assert comparisons['origin/JFK']['current'] == 0
    assert {alert['group'] for alert in degraded_snapshot['alerts']} == {'origin/JFK', 'carrier/7'}
    assert all(alert['kind'] == 'performance_drop' for alert in degraded_snapshot['alerts'])
    print('Após as labels: F1 global 0,98. Alerta em JFK e na companhia 7.')

    recovery_request = record_predictions(recovery_day, normal_rows)
    journal.append('labels', recovery_request, {'labels': true_labels})
    recovery_snapshot = snapshot_for_day(recovery_day)
    assert recovery_snapshot['alerts'] == []
    assert recovery_snapshot['performance']['origin/JFK']['current'] == 1
    assert recovery_snapshot['performance']['origin/JFK']['status'] == 'no_alert'
    assert snapshot_for_day(degraded_day)['performance']['origin/JFK']['status'] == 'alert'
    print('Dia seguinte: F1 de JFK voltou a 1,00. O dia da queda continua no histórico.')


def test_input_drift_is_independent_of_performance():
    reference_profile = Profile()
    observed_profile = Profile()
    for index in range(300):
        label = CLASSES[index % 3]
        row = {**input_groups('ATL', 7, 900), 'prediction': label}
        reference_profile.add(row, label)
        observed_origin = 'JFK' if index < 150 else 'ATL'
        observed_profile.add({**row, 'origin': observed_origin}, label)

    reference = reference_profile.export()
    observed = observed_profile.export()
    alerts = input_alerts(observed, reference)
    assert [alert['kind'] for alert in alerts] == ['input_drift']

    performance = compare_performance(observed['groups'], reference['groups'])
    assert performance['all']['status'] == 'no_alert'


def test_performance_reports_why_it_cannot_alert():
    historical = {
        'f1_macro': 0.90,
        'matched': 300,
        'matrix': [[100, 0, 0], [0, 100, 0], [0, 0, 100]],
    }
    observed = {**historical, 'f1_macro': 0.80, 'coverage': 0.90}
    carrier_group = 'carrier/7'

    def compare_carrier(current, baseline=historical):
        reference_groups = {carrier_group: baseline} if baseline else {}
        return compare_performance({carrier_group: current}, reference_groups)[carrier_group]

    assert compare_carrier(observed, baseline=None)['status'] == 'missing_reference'
    assert compare_carrier({**observed, 'coverage': 0.89})['reason'] == 'low_coverage'
    assert compare_carrier({**observed, 'matched': 199})['reason'] == 'too_few_labelled_flights'
    assert compare_carrier(observed, baseline={**historical, 'matched': 199})['reason'] == 'too_few_labelled_flights'
    missing_class_matrix = [[200, 0, 0], [0, 100, 0], [0, 0, 0]]
    assert compare_carrier({**observed, 'matrix': missing_class_matrix})['reason'] == 'missing_class'
    assert compare_carrier(observed)['status'] == 'alert'  # Exactly 0.10 F1 drop, with 90% coverage.

    global_result = compare_performance({'all': {**observed, 'f1_macro': 0.85}}, {'all': historical})
    assert global_result['all']['status'] == 'alert'  # Exactly 0.05 F1 drop.


def test_worker_tracks_orphan_then_mature_unlabelled_batch(tmp_path, monkeypatch):
    journal = Journal(tmp_path / 'events.sqlite')
    request = SimpleNamespace(mode='sandbox', request_id='r', round_id='test')
    journal.append('labels', request, {'labels': ['on_time']})
    monkeypatch.delenv('MLFLOW_TRACKING_URI', raising=False)

    def stop_after_refresh(_):
        raise StopIteration

    monkeypatch.setattr('src.monitoring.report.time.sleep', stop_after_refresh)

    def read_report_after_refresh():
        with pytest.raises(StopIteration):
            watch(journal, tmp_path, ordered=False, interval=60, grace_hours=0)
        report_path, = (tmp_path / 'reports').glob('*.json')
        return json.loads(report_path.read_text())

    labels_only_report = read_report_after_refresh()
    assert labels_only_report['orphan_label_batches'] == 1

    # These labels have no IDs and the worker requires them for matching.
    row = {**input_groups('ATL', 7, None), 'id': None, 'prediction': 'on_time'}
    journal.append('prediction', request, {'rows': [row], 'version': '2'})
    overdue_report = read_report_after_refresh()
    assert overdue_report['orphan_label_batches'] == 0
    assert overdue_report['versions']['2']['alerts'] == [{'kind': 'labels_overdue', 'flights': 1}]


def test_worker_reports_late_distance_alert(tmp_path, monkeypatch, caplog):
    flight_day = '2024-02-01'
    version = '15'
    flight_count = 1_000
    request = SimpleNamespace(mode='sandbox', request_id='trial-v15')
    journal = Journal(tmp_path / 'events.sqlite')
    row = {
        **input_groups('ATL', 7, 100),
        'prediction': 'on_time',
        'flight_day': flight_day,
        'departure_hhmm': 2100,
        'distance_miles': 100,
        'id': None,
    }
    journal.append('prediction', request, {'rows': [row] * flight_count, 'version': version})
    performance = Profile()
    performance.add(row, 'on_time')
    write_json(tmp_path / f'reference-{version}.json', {**performance.export(), 'version': version})
    monkeypatch.delenv('MLFLOW_TRACKING_URI', raising=False)

    report_path = tmp_path / 'flight-days' / request.mode / f'{flight_day}.json'
    snapshots = []

    def install_distance_reference():
        write_json(tmp_path / f'distance-reference-{version}.json', {
            'version': version,
            'late_distance_baseline': distance_baseline([100, 300] * 1000),
        })

    def deliver_labels():
        journal.append('labels', request, {'labels': ['on_time'] * flight_count})

    actions_after_refresh = iter((install_distance_reference, deliver_labels))

    def after_refresh(_):
        report = json.loads(report_path.read_text(encoding='utf-8'))
        snapshots.append(report['versions'][version])
        next(actions_after_refresh)()  # Stops the worker after recording the third snapshot.

    monkeypatch.setattr('src.monitoring.report.time.sleep', after_refresh)
    with pytest.raises(StopIteration):
        watch(journal, tmp_path, ordered=True, interval=60, trial_late_alert=True)

    missing, before_labels, after_labels = snapshots
    assert missing['distance_drift']['alert_status'] == 'missing_distance_reference'
    assert before_labels['distance_drift']['alert_status'] == 'alert'
    assert before_labels['groups']['all']['matched'] == 0
    assert before_labels['alerts'][0]['kind'] == 'distance_drift'
    assert after_labels['groups']['all']['matched'] == flight_count
    assert after_labels['alerts'] == before_labels['alerts']
    assert sum('Distance drift mode=' in message for message in caplog.messages) == 1
    print('Referência instalada: alerta ativo com 0 labels. Após 1000 labels: PSI mantido e métricas atualizadas.')
