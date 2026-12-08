from contextlib import closing
from types import SimpleNamespace
import json

import pytest

from src.monitoring.alerts import compare_performance, input_alerts
from src.monitoring.drift import distance_baseline
from src.monitoring.profile import Profile
from src.monitoring.flights import input_groups
from src.monitoring.report import daily_snapshot, report, watch
from src.monitoring.matching import CLASSES
from src.monitoring.json_io import write_json
from src.monitoring.store import Journal


def test_labels_before_prediction_and_conflicting_replay(tmp_path):
    journal = Journal(tmp_path / 'events.sqlite')
    scope = SimpleNamespace(mode='live', request_id='r', round_id=1)
    journal.append('labels', scope, {'labels': ['on_time']})
    row = {**input_groups('JFK', 7, 100), 'id': None, 'prediction': 'on_time'}
    payload = {'rows': [row], 'version': '2'}
    journal.append('prediction', scope, payload)
    with closing(journal.connect()) as db:
        assert report(db, 'live', '1', None, True)['batch_status'] == {'matched': 1}
        journal.append('prediction', scope, {**payload, 'version': '3'})
        result = report(db, 'live', '1', None, True)
        assert result['batch_status'] == {'conflicting_predictions': 1}
        assert result['versions']['2']['groups']['all']['coverage'] == 0


def test_performance_drop_and_recovery_by_group(tmp_path):
    journal = Journal(tmp_path / 'events.sqlite')
    historical = Profile()
    normal_rows, degraded_rows, truths = [], [], []
    for i in range(15000):
        truth = CLASSES[i % 3]
        subgroup = i < 300
        groups = input_groups('JFK' if subgroup else 'ATL', 7 if subgroup else 8, 900)
        normal = {**groups, 'id': None, 'prediction': truth}
        degraded = {**normal, 'prediction': CLASSES[(i + 1) % 3]} if subgroup else normal
        historical.add(normal, truth)
        normal_rows.append(normal)
        degraded_rows.append(degraded)
        truths.append(truth)
    write_json(tmp_path / 'distance-reference-15.json', {
        'version': '15', 'late_distance_baseline': distance_baseline([100, 300]),
    })

    def snapshot(day):
        with closing(journal.connect()) as db:
            return daily_snapshot(db, 'sandbox', day, True, tmp_path, False)['versions']['15']

    def add_predictions(day, rows):
        scope = SimpleNamespace(mode='sandbox', request_id=day)
        journal.append('prediction', scope, {
            'version': '15', 'rows': [dict(row, flight_day=day) for row in rows],
        })
        return scope

    normal = add_predictions('2024-02-01', normal_rows)
    journal.append('labels', normal, {'labels': truths})
    assert snapshot('2024-02-01')['performance']['all']['status'] == 'missing_reference'
    write_json(tmp_path / 'reference-15.json', {**historical.export(), 'version': '15'})
    assert snapshot('2024-02-01')['alerts'] == []
    bad = add_predictions('2024-02-02', degraded_rows)
    before_labels = snapshot('2024-02-02')
    assert before_labels['alerts'] == []
    assert before_labels['performance']['origin/JFK']['reason'] == 'low_coverage'
    print('Antes das labels: dados insuficientes para avaliar JFK.')

    journal.append('labels', bad, {'labels': truths})
    degraded = snapshot('2024-02-02')
    comparisons = degraded['performance']
    assert comparisons['all']['current'] == 0.98
    assert comparisons['all']['status'] == 'no_alert'
    assert comparisons['origin/JFK']['current'] == 0
    assert {alert['group'] for alert in degraded['alerts']} == {'origin/JFK', 'carrier/7'}
    assert all(alert['kind'] == 'performance_drop' for alert in degraded['alerts'])
    print('Após as labels: F1 global 0,98. Alerta em JFK e na companhia 7.')

    recovered = add_predictions('2024-02-03', normal_rows)
    journal.append('labels', recovered, {'labels': truths})
    result = snapshot('2024-02-03')
    assert result['alerts'] == []
    assert result['performance']['origin/JFK']['current'] == 1
    assert result['performance']['origin/JFK']['status'] == 'no_alert'
    assert snapshot('2024-02-02')['performance']['origin/JFK']['status'] == 'alert'
    print('Dia seguinte: F1 de JFK voltou a 1,00. O dia da queda continua no histórico.')


def test_input_drift_is_independent_of_performance():
    baseline, shifted = Profile(), Profile()
    for i in range(300):
        label = CLASSES[i % 3]
        row = {**input_groups('ATL', 7, 900), 'prediction': label}
        baseline.add(row, label)
        shifted.add({**row, 'origin': 'JFK' if i < 150 else 'ATL'}, label)
    reference = baseline.export()
    result = shifted.export()
    assert [alert['kind'] for alert in input_alerts(result, reference)] == ['input_drift']
    assert compare_performance(result['groups'], reference['groups'])['all']['status'] == 'no_alert'


def test_performance_reports_why_it_cannot_alert():
    historical = {'f1_macro': 0.90, 'matched': 300, 'matrix': [[100, 0, 0], [0, 100, 0], [0, 0, 100]]}
    current = {**historical, 'f1_macro': 0.80, 'coverage': 0.90}

    def compare(result, baseline=historical):
        return compare_performance({'carrier/7': result}, {'carrier/7': baseline} if baseline else {})['carrier/7']

    assert compare(current, None)['status'] == 'missing_reference'
    assert compare({**current, 'coverage': 0.89})['reason'] == 'low_coverage'
    assert compare({**current, 'matched': 199})['reason'] == 'too_few_labelled_flights'
    assert compare(current, {**historical, 'matched': 199})['reason'] == 'too_few_labelled_flights'
    assert compare({**current, 'matrix': [[200, 0, 0], [0, 100, 0], [0, 0, 0]]})['reason'] == 'missing_class'
    assert compare(current)['status'] == 'alert'  # Exactly 0.10 F1 drop, with 90% coverage.
    global_result = compare_performance({'all': {**current, 'f1_macro': 0.85}}, {'all': historical})
    assert global_result['all']['status'] == 'alert'  # Exactly 0.05 F1 drop.


def test_worker_tracks_orphan_then_mature_unlabelled_batch(tmp_path, monkeypatch):
    journal = Journal(tmp_path / 'events.sqlite')
    scope = SimpleNamespace(mode='sandbox', request_id='r', round_id='test')
    journal.append('labels', scope, {'labels': ['on_time']})
    monkeypatch.delenv('MLFLOW_TRACKING_URI', raising=False)

    def stop_after_refresh(_):
        raise StopIteration

    monkeypatch.setattr('src.monitoring.report.time.sleep', stop_after_refresh)

    def refresh():
        with pytest.raises(StopIteration):
            watch(journal, tmp_path, False, 60, grace_hours=0)
        path, = (tmp_path / 'reports').glob('*.json')
        return json.loads(path.read_text())

    assert refresh()['orphan_label_batches'] == 1
    row = {**input_groups('ATL', 7, None), 'id': None, 'prediction': 'on_time'}
    journal.append('prediction', scope, {'rows': [row], 'version': '2'})
    result = refresh()
    assert result['orphan_label_batches'] == 0
    assert result['versions']['2']['alerts'] == [{'kind': 'labels_overdue', 'flights': 1}]


def test_worker_reports_late_distance_alert(tmp_path, monkeypatch, caplog):
    day = '2024-02-01'
    scope = SimpleNamespace(mode='sandbox', request_id='trial-v15')
    journal = Journal(tmp_path / 'events.sqlite')
    row = {**input_groups('ATL', 7, 100), 'prediction': 'on_time',
           'flight_day': day, 'departure_hhmm': 2100, 'distance_miles': 100, 'id': None}
    journal.append('prediction', scope, {'rows': [row] * 1000, 'version': '15'})
    performance = Profile()
    performance.add(row, 'on_time')
    write_json(tmp_path / 'reference-15.json', {**performance.export(), 'version': '15'})
    monkeypatch.delenv('MLFLOW_TRACKING_URI', raising=False)

    report_path = tmp_path / 'flight-days' / 'sandbox' / f'{day}.json'
    snapshots = []

    def after_refresh(_):
        snapshot = json.loads(report_path.read_text(encoding='utf-8'))['versions']['15']
        snapshots.append(snapshot)
        if len(snapshots) == 1:
            write_json(tmp_path / 'distance-reference-15.json', {
                'version': '15', 'late_distance_baseline': distance_baseline([100, 300] * 1000),
            })
        elif len(snapshots) == 2:
            journal.append('labels', scope, {'labels': ['on_time'] * 1000})
        else:
            raise StopIteration

    monkeypatch.setattr('src.monitoring.report.time.sleep', after_refresh)
    with pytest.raises(StopIteration):
        watch(journal, tmp_path, True, 60, trial_late_alert=True)

    missing, before_labels, after_labels = snapshots
    assert missing['distance_drift']['alert_status'] == 'missing_distance_reference'
    assert before_labels['distance_drift']['alert_status'] == 'alert'
    assert before_labels['groups']['all']['matched'] == 0
    assert before_labels['alerts'][0]['kind'] == 'distance_drift'
    assert after_labels['groups']['all']['matched'] == 1000
    assert after_labels['alerts'] == before_labels['alerts']
    assert sum('Distance drift mode=' in message for message in caplog.messages) == 1
    print('Referência instalada: alerta ativo com 0 labels. Após 1000 labels: PSI mantido e métricas atualizadas.')
