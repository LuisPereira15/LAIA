import json
from contextlib import closing
from types import SimpleNamespace

import pytest

from src.api.schemas import FlightInstance
from src.monitoring.daily_report import report_flight_day
from src.monitoring.drift import distance_baseline
from src.monitoring.flights import input_groups, prediction_batch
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


def test_distance_drift_before_labels(tmp_path):
    baseline = [100, 200, 300, 400, 450] * 40
    reference = {'version': '14', 'distance_baseline': distance_baseline(baseline)}
    (tmp_path / 'reference-14.json').write_text(json.dumps(reference), encoding='utf-8')
    journal = Journal(tmp_path / 'events.sqlite')
    cases = {
        '2024-02-01': baseline,
        '2024-02-02': [100] * 160 + [200, 300, 400, 450] * 10,
    }

    for day, distances in cases.items():
        instances = [FlightInstance(FL_DATE=day, ORIGIN='JFK', OP_CARRIER_AIRLINE_ID=7, DISTANCE=miles)
                     for miles in [*distances, None]]
        size = len(instances)
        batch = prediction_batch(instances, ['on_time'] * size, [False] * size, [[] for _ in instances], '14')
        scope = SimpleNamespace(mode='live', request_id=day)
        journal.append('prediction', scope, batch)

    with closing(journal.connect()) as db:
        stable, shifted = [report_flight_day(db, 'live', day, reference_dir=tmp_path)['versions']['14']
                           for day in cases]
    assert stable['inputs'] == shifted['inputs']  # Same airport, airline and old <500-mile band.
    for report in (stable, shifted):
        assert report['groups']['all']['matched'] == 0
        assert report['groups']['all']['flights'] == 201
        assert report['distance_drift']['valid_flights'] == 200
        assert report['distance_drift']['status'] == 'measured'
    assert stable['distance_drift']['psi'] == 0
    assert shifted['distance_drift']['psi'] == pytest.approx(0.6 * (1.386 - (-1.386)), abs=0.005)
    print(f"Distribuição habitual: PSI={stable['distance_drift']['psi']:.3f}")
    print(f"Mais voos curtos: PSI={shifted['distance_drift']['psi']:.3f} (sem labels nos dois casos)")


def test_distance_drift_with_legacy_prediction(tmp_path):
    journal = Journal(tmp_path / 'events.sqlite')
    scope = SimpleNamespace(mode='live', request_id='legacy')
    day = '2024-02-01'
    flights = [FlightInstance(FL_DATE=day, ORIGIN='JFK', DISTANCE=250)]
    batch = prediction_batch(flights, ['on_time'], [False], [[]], '14')
    legacy = {**batch, 'rows': [{key: value for key, value in batch['rows'][0].items()
                               if key not in ('distance_miles', 'departure_hhmm')}]}
    journal.append('prediction', scope, legacy)
    journal.append('prediction', scope, batch)
    journal.append('labels', scope, {'labels': ['on_time']})
    reference_path = tmp_path / 'reference-14.json'
    reference_path.write_text(json.dumps({'version': '14'}), encoding='utf-8')

    with closing(journal.connect()) as db:
        summary = report_flight_day(db, 'live', day, reference_dir=tmp_path)['versions']['14']
        assert summary['groups']['all']['matched'] == 1
        assert summary['distance_drift']['status'] == 'missing_distance_reference'
        reference = {'version': '14', 'distance_baseline': distance_baseline([100, 300])}
        reference_path.write_text(json.dumps(reference), encoding='utf-8')
        summary = report_flight_day(db, 'live', day, reference_dir=tmp_path)['versions']['14']
        assert summary['distance_drift'] == {'valid_flights': 0, 'psi': None, 'status': 'no_valid_distances'}


def test_trial_late_distance_alert(tmp_path):
    baseline = distance_baseline([100, 300] * 1000)
    reference = {
        'version': '15',
        'distance_baseline': distance_baseline([100] * 1800 + [300] * 200),
        'late_distance_baseline': baseline,
    }
    ref_path = tmp_path / 'distance-reference-15.json'
    ref_path.write_text(json.dumps(reference), encoding='utf-8')
    journal = Journal(tmp_path / 'events.sqlite')
    cases = [
        ('2024-02-01', 580, 420, 'no_alert'),
        ('2024-02-02', 590, 410, 'alert'),
        ('2024-02-03', 800, 199, 'insufficient_data'),
    ]
    for day, short_count, long_count, expected in cases:
        # Both endpoints count. Flights just outside the window and missing
        # values must not help a window reach the minimum of 1000.
        observations = [(2045, 100)] * short_count + [(2359, 300)] * long_count
        observations += [(2044, 100), (2400, 100), (None, 100), (2100, None)]
        flights = [FlightInstance(FL_DATE=day, CRS_DEP_TIME=time, DISTANCE=miles)
                   for time, miles in observations]
        size = len(flights)
        payload = prediction_batch(flights, ['on_time'] * size, [False] * size, [()] * size, '15')
        journal.append('prediction', SimpleNamespace(mode='live', request_id=day), payload)
        with closing(journal.connect()) as db:
            summary = report_flight_day(db, 'live', day, reference_dir=tmp_path,
                                        trial_late_alert=True)['versions']['15']
        drift = summary['distance_drift']
        assert summary['groups']['all']['matched'] == 0
        assert drift['valid_flights'] == short_count + long_count
        assert drift['alert_status'] == expected
        assert drift['min_flights'] == 1000 and drift['psi_limit'] == 0.03
        assert (drift['psi'] > 0.03) == (expected != 'no_alert')
        print(f"{day}: {drift['valid_flights']} voos, PSI={drift['psi']:.4f}, {expected}")

    reference.pop('late_distance_baseline')
    ref_path.write_text(json.dumps(reference), encoding='utf-8')
    with closing(journal.connect()) as db:
        result = report_flight_day(db, 'live', '2024-02-02', reference_dir=tmp_path, trial_late_alert=True)
    drift = result['versions']['15']['distance_drift']
    assert drift['alert_status'] == 'missing_distance_reference'
    assert drift['psi'] is None
