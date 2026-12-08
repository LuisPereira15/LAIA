import pytest
from contextlib import closing
from types import SimpleNamespace
from src.monitoring.daily_report import report_flight_day
from src.monitoring.flights import input_groups
from src.monitoring.store import Journal

def test_report_metrics_by_airline_and_origin(tmp_path):
    journal = Journal(tmp_path / 'events.sqlite')
    scope = SimpleNamespace(mode='sandbox', request_id='scored', round_id='demo')
    flights = [
        ('ATL', 7, 'on_time'),
        ('JFK', 7, 'moderate_delay'),
        ('JFK', 8, 'severe_delay'),
    ]
    rows = [{**input_groups(origin, carrier, 900), 'prediction': prediction, 'flight_day': '2024-02-01'}
            for origin, carrier, prediction in flights]
    journal.append('prediction', scope, {'rows': rows, 'version': '1'})
    journal.append('labels', scope, {'labels': ['on_time', 'severe_delay', 'severe_delay']})
    pending = SimpleNamespace(mode='sandbox', request_id='awaiting', round_id='demo')
    journal.append('prediction', pending, {'rows': [rows[0]], 'version': '1'})

    with closing(journal.connect()) as db:
        groups = report_flight_day(db, 'sandbox', '2024-02-01')['versions']['1']['groups']
    # Expected flights, matched flights, macro F1 and severe-delay recall.
    expected = {
        'all': (4, 3, 5/9, 0.5),
        'origin/ATL': (2, 1, 1/3, None),
        'origin/JFK': (2, 2, 2/9, 0.5),
        'carrier/7': (3, 2, 1/3, 0.0),
        'carrier/8': (1, 1, 1/3, 1.0),
    }
    assert groups.keys() == expected.keys()
    assert groups['all']['matrix'] == [[1, 0, 0], [0, 0, 0], [0, 1, 1]]
    for name, (flights, matched, f1, recall) in expected.items():
        group = groups[name]
        assert (group['flights'], group['matched']) == (flights, matched)
        assert group['coverage'] == matched / flights
        assert group['f1_macro'] == pytest.approx(f1)
        assert group['severe_recall'] == recall
        print(f"{name}: {matched}/{flights} avaliados, F1={group['f1_macro']:.3f}, "
              f"recall grave={group['severe_recall']}")
