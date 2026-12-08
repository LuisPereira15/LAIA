from contextlib import closing
from types import SimpleNamespace

import pandas as pd
import pytest

from src.monitoring.flights import input_groups
from src.monitoring.reference import build_reference
from src.monitoring.daily_report import report_flight_day
from src.monitoring.store import Journal


def test_training_inputs_and_held_out_performance():
    config = {'features': {'target': 'truth', 'numeric': ['DISTANCE'], 'temporal': [],
                           'categorical': [], 'time_hhmm': []},
              'data': {'train_year': 2022, 'test_year': 2023},
              'training': {'refit_on_train_and_test': True}}
    train = pd.DataFrame({'ORIGIN_AIRPORT': ['ATL', 'ATL'], 'AIRLINE_ID': [7, 7], 'DISTANCE': [100, 200]})
    test = pd.DataFrame({'ORIGIN_AIRPORT': ['JFK'], 'AIRLINE_ID': [8], 'DISTANCE': [900], 'truth': ['on_time']})

    class EvaluationModel:
        def predict(self, frame):
            return ['on_time'] * len(frame)

    ref = build_reference(EvaluationModel(), train, test, config, expected_f1=1/3)
    assert ref['inputs']['origin'] == {'ATL': 2}
    assert ref['groups'].keys() == {'all', 'origin/JFK', 'carrier/8'}
    assert ref['source']['production_refitted'] is True
    print('Entradas de referência: 2 voos de ATL no treino. Desempenho: 1 voo de JFK no teste.')
    with pytest.raises(ValueError, match='test_f1_macro'):
        build_reference(EvaluationModel(), train, test, config, expected_f1=1)


def test_late_labels_update_scheduled_flight_days(tmp_path):
    journal = Journal(tmp_path / 'events.sqlite')
    batch = SimpleNamespace(mode='live', request_id='r')
    row = {**input_groups('ATL', 7, 100), 'prediction': 'on_time'}
    rows = [dict(row, flight_day='2024-02-01'), dict(row, flight_day='2024-02-02'), row]
    journal.append('prediction', batch, {'rows': rows, 'version': '7'})

    def summary(day):
        with closing(journal.connect()) as db:
            return report_flight_day(db, 'live', day)['versions']['7']['groups']['all']

    assert summary('2024-02-01')['matched'] == 0
    journal.append('labels', batch, {'labels': ['severe_delay', 'on_time', 'on_time']})
    first = summary('2024-02-01')
    second = summary('2024-02-02')
    assert first['flights'] == first['matched'] == second['flights'] == second['matched'] == 1
    assert first['matrix'][2][0] == 1
    assert second['matrix'][0][0] == 1
    print('Após as labels: 1 de fevereiro tem 1 erro e 2 de fevereiro tem 1 acerto.')
