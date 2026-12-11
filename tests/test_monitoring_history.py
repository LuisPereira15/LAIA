import json
import sys
from contextlib import closing
from types import SimpleNamespace

import pandas as pd
import pytest

from src.monitoring import reference
from src.monitoring.daily_report import report_flight_day
from src.monitoring.flights import input_groups
from src.monitoring.store import Journal
from src.training.train import dataset_sha256


def test_training_inputs_and_held_out_performance():
    config = {
        'features': {
            'target': 'truth',
            'numeric': ['DISTANCE'],
            'temporal': [],
            'categorical': [],
            'time_hhmm': [],
        },
        'data': {'train_year': 2022, 'test_year': 2023},
        'training': {'refit_on_train_and_test': True},
    }
    training_flights = pd.DataFrame({
        'ORIGIN_AIRPORT': ['ATL'] * 3,
        'AIRLINE_ID': [7] * 3,
        'DISTANCE': [100, 200, 300],
        'DEPARTURE_TIME': [1800, 2045, 2359],
    })
    test_flights = pd.DataFrame({
        'ORIGIN_AIRPORT': ['JFK'],
        'AIRLINE_ID': [8],
        'DISTANCE': [900],
        'truth': ['on_time'],
    })

    class EvaluationModel:
        def predict(self, frame):
            return ['on_time'] * len(frame)

    result = reference.build_reference(
        EvaluationModel(), training_flights, test_flights, config, expected_f1=1 / 3,
    )
    assert result['inputs']['origin'] == {'ATL': 3}
    assert sum(result['distance_baseline']['counts']) == 3
    assert sum(result['late_distance_baseline']['counts']) == 2
    assert result['groups'].keys() == {'all', 'origin/JFK', 'carrier/8'}
    assert result['source']['production_refitted'] is True
    print('Referência: 3 voos de ATL no treino (2 ao fim do dia). Desempenho: 1 voo de JFK no teste.')
    with pytest.raises(ValueError, match='test_f1_macro'):
        reference.build_reference(
            EvaluationModel(), training_flights, test_flights, config, expected_f1=1,
        )


def test_late_labels_update_scheduled_flight_days(tmp_path):
    journal = Journal(tmp_path / 'events.sqlite')
    batch = SimpleNamespace(mode='live', request_id='r')
    version = '7'
    first_day = '2024-02-01'
    second_day = '2024-02-02'
    row = {**input_groups('ATL', 7, 100), 'prediction': 'on_time'}
    rows = [
        dict(row, flight_day=first_day),
        dict(row, flight_day=second_day),
        row,  # This flight has no scheduled date.
    ]
    journal.append('prediction', batch, {'rows': rows, 'version': version})

    def summary_for_day(day):
        with closing(journal.connect()) as db:
            report = report_flight_day(db, batch.mode, day)
        return report['versions'][version]['groups']['all']

    assert summary_for_day(first_day)['matched'] == 0
    journal.append('labels', batch, {'labels': ['severe_delay', 'on_time', 'on_time']})

    first_day_summary = summary_for_day(first_day)
    second_day_summary = summary_for_day(second_day)
    assert (first_day_summary['flights'], first_day_summary['matched']) == (1, 1)
    assert (second_day_summary['flights'], second_day_summary['matched']) == (1, 1)
    assert first_day_summary['matrix'][2][0] == 1  # A severe delay predicted as on time.
    assert second_day_summary['matrix'][0][0] == 1  # A correct on-time prediction.
    print('Após as labels: 1 de fevereiro tem 1 erro e 2 de fevereiro tem 1 acerto.')


def test_distance_reference_export_after_production_refit(tmp_path, monkeypatch):
    csv = tmp_path / 'flights.csv'
    csv.write_text(
        'YEAR,MONTH,DEPARTURE_TIME,DISTANCE,truth\n'
        '2022,1,1900,100,on_time\n'
        '2022,1,2045,200,on_time\n'
        '2022,1,2359,300,on_time\n'
        '2023,1,2200,900,on_time\n',
        encoding='utf-8',
    )
    config = {
        'features': {
            'target': 'truth',
            'numeric': ['DISTANCE'],
            'temporal': ['MONTH'],
            'categorical': [],
            'time_hhmm': ['DEPARTURE_TIME'],
        },
        'data': {
            'train_year': 2022,
            'test_year': 2023,
            'validation_start_month': 10,
            'sample_size': 3,
            'random_seed': 42,
        },
        'training': {'refit_on_train_and_test': True},
    }
    run_id = 'run15'
    model_version = '15'
    fingerprint = dataset_sha256(csv)
    run = SimpleNamespace(data=SimpleNamespace(tags={'dataset_sha256': fingerprint}))
    client = SimpleNamespace(
        get_model_version=lambda name, version: SimpleNamespace(version=version, run_id=run_id),
        get_run=lambda requested_run_id: run,
    )
    monkeypatch.setattr(reference, 'MlflowClient', lambda: client)
    monkeypatch.setattr(reference.mlflow.artifacts, 'load_dict', lambda uri: config)
    monkeypatch.setattr(sys, 'argv', [
        'reference', '--version', model_version, '--distance-only',
        '--csv', str(csv), '--output-dir', str(tmp_path),
    ])

    reference.main()

    distance_reference_path = tmp_path / f'distance-reference-{model_version}.json'
    result = json.loads(distance_reference_path.read_text(encoding='utf-8'))
    assert result['run_id'] == run_id
    assert result['dataset_sha256'] == fingerprint
    assert result['source']['scope'] == 'distance_input_only'
    assert sum(result['distance_baseline']['counts']) == 3
    assert sum(result['late_distance_baseline']['counts']) == 2
    assert not (tmp_path / f'reference-{model_version}.json').exists()
