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
    mode = 'sandbox'
    flight_day = '2024-02-01'
    model_version = '1'
    scored_request = SimpleNamespace(mode=mode, request_id='scored', round_id='demo')
    flight_predictions = [
        ('ATL', 7, 'on_time'),
        ('JFK', 7, 'moderate_delay'),
        ('JFK', 8, 'severe_delay'),
    ]
    rows = [
        {
            **input_groups(origin, carrier, 900),
            'prediction': prediction,
            'flight_day': flight_day,
        }
        for origin, carrier, prediction in flight_predictions
    ]
    journal.append('prediction', scored_request, {'rows': rows, 'version': model_version})
    journal.append('labels', scored_request, {'labels': ['on_time', 'severe_delay', 'severe_delay']})
    pending_request = SimpleNamespace(mode=mode, request_id='awaiting', round_id='demo')
    journal.append('prediction', pending_request, {'rows': [rows[0]], 'version': model_version})

    with closing(journal.connect()) as db:
        report = report_flight_day(db, mode, flight_day)
    groups = report['versions'][model_version]['groups']

    # Expected flights, matched flights, macro F1 and severe-delay recall.
    expected_groups = {
        'all': (4, 3, 5 / 9, 0.5),
        'origin/ATL': (2, 1, 1 / 3, None),
        'origin/JFK': (2, 2, 2 / 9, 0.5),
        'carrier/7': (3, 2, 1 / 3, 0.0),
        'carrier/8': (1, 1, 1 / 3, 1.0),
    }
    assert groups.keys() == expected_groups.keys()
    assert groups['all']['matrix'] == [[1, 0, 0], [0, 0, 0], [0, 1, 1]]
    for group_name, (flights, matched, f1, recall) in expected_groups.items():
        metrics = groups[group_name]
        assert (metrics['flights'], metrics['matched']) == (flights, matched)
        assert metrics['coverage'] == matched / flights
        assert metrics['f1_macro'] == pytest.approx(f1)
        assert metrics['severe_recall'] == recall
        print(f"{group_name}: {matched}/{flights} avaliados, F1={metrics['f1_macro']:.3f}, "
              f"recall grave={metrics['severe_recall']}")


def test_distance_drift_before_labels(tmp_path):
    model_version = '14'
    mode = 'live'
    stable_day = '2024-02-01'
    shifted_day = '2024-02-02'
    baseline_distances = [100, 200, 300, 400, 450] * 40
    reference = {'version': model_version, 'distance_baseline': distance_baseline(baseline_distances)}
    reference_path = tmp_path / f'reference-{model_version}.json'
    reference_path.write_text(json.dumps(reference), encoding='utf-8')

    journal = Journal(tmp_path / 'events.sqlite')
    distances_by_day = {
        stable_day: baseline_distances,
        shifted_day: [100] * 160 + [200, 300, 400, 450] * 10,
    }

    for day, distances in distances_by_day.items():
        flights = [
            FlightInstance(FL_DATE=day, ORIGIN='JFK', OP_CARRIER_AIRLINE_ID=7, DISTANCE=miles)
            for miles in [*distances, None]
        ]
        flight_count = len(flights)
        batch = prediction_batch(
            flights, ['on_time'] * flight_count, [False] * flight_count,
            [[] for _ in flights], model_version,
        )
        request = SimpleNamespace(mode=mode, request_id=day)
        journal.append('prediction', request, batch)

    with closing(journal.connect()) as db:
        stable = report_flight_day(db, mode, stable_day, reference_dir=tmp_path)['versions'][model_version]
        shifted = report_flight_day(db, mode, shifted_day, reference_dir=tmp_path)['versions'][model_version]

    assert stable['inputs'] == shifted['inputs']  # Same airport, airline and <500-mile band.
    for report in (stable, shifted):
        all_flights = report['groups']['all']
        distance_drift = report['distance_drift']
        assert all_flights['matched'] == 0
        assert all_flights['flights'] == 201
        assert distance_drift['valid_flights'] == 200
        assert distance_drift['status'] == 'measured'
    assert stable['distance_drift']['psi'] == 0
    expected_shifted_psi = 0.6 * (1.386 - (-1.386))
    assert shifted['distance_drift']['psi'] == pytest.approx(expected_shifted_psi, abs=0.005)
    print(f"Distribuição habitual: PSI={stable['distance_drift']['psi']:.3f}")
    print(f"Mais voos curtos: PSI={shifted['distance_drift']['psi']:.3f} (sem labels nos dois casos)")


def test_distance_drift_with_legacy_prediction(tmp_path):
    journal = Journal(tmp_path / 'events.sqlite')
    request = SimpleNamespace(mode='live', request_id='legacy')
    flight_day = '2024-02-01'
    model_version = '14'
    flights = [FlightInstance(FL_DATE=flight_day, ORIGIN='JFK', DISTANCE=250)]
    current_batch = prediction_batch(flights, ['on_time'], [False], [[]], model_version)
    legacy_row = {
        key: value
        for key, value in current_batch['rows'][0].items()
        if key not in ('distance_miles', 'departure_hhmm')
    }

    journal.append('prediction', request, {**current_batch, 'rows': [legacy_row]})
    journal.append('prediction', request, current_batch)
    journal.append('labels', request, {'labels': ['on_time']})
    reference_path = tmp_path / f'reference-{model_version}.json'
    reference_path.write_text(json.dumps({'version': model_version}), encoding='utf-8')

    with closing(journal.connect()) as db:
        report = report_flight_day(db, request.mode, flight_day, reference_dir=tmp_path)
        without_baseline = report['versions'][model_version]
        assert without_baseline['groups']['all']['matched'] == 1
        assert without_baseline['distance_drift']['status'] == 'missing_distance_reference'

        reference = {'version': model_version, 'distance_baseline': distance_baseline([100, 300])}
        reference_path.write_text(json.dumps(reference), encoding='utf-8')
        report = report_flight_day(db, request.mode, flight_day, reference_dir=tmp_path)
        with_baseline = report['versions'][model_version]
        assert with_baseline['distance_drift'] == {
            'valid_flights': 0,
            'psi': None,
            'status': 'no_valid_distances',
        }


def test_trial_late_distance_alert(tmp_path):
    model_version = '15'
    mode = 'live'
    alert_day = '2024-02-02'
    psi_limit = 0.03
    late_baseline = distance_baseline([100, 300] * 1000)
    reference = {
        'version': model_version,
        'distance_baseline': distance_baseline([100] * 1800 + [300] * 200),
        'late_distance_baseline': late_baseline,
    }
    reference_path = tmp_path / f'distance-reference-{model_version}.json'
    reference_path.write_text(json.dumps(reference), encoding='utf-8')

    journal = Journal(tmp_path / 'events.sqlite')
    cases = [
        ('2024-02-01', 580, 420, 'no_alert'),
        (alert_day, 590, 410, 'alert'),
        ('2024-02-03', 800, 199, 'insufficient_data'),
    ]
    excluded_observations = [(2044, 100), (2400, 100), (None, 100), (2100, None)]
    for day, short_count, long_count, expected_status in cases:
        # The late window includes 20:45 and 23:59.
        eligible_observations = [(2045, 100)] * short_count + [(2359, 300)] * long_count
        observations = eligible_observations + excluded_observations
        flights = [
            FlightInstance(FL_DATE=day, CRS_DEP_TIME=departure, DISTANCE=miles)
            for departure, miles in observations
        ]
        flight_count = len(flights)
        batch = prediction_batch(
            flights, ['on_time'] * flight_count, [False] * flight_count,
            [()] * flight_count, model_version,
        )
        journal.append('prediction', SimpleNamespace(mode=mode, request_id=day), batch)

        with closing(journal.connect()) as db:
            report = report_flight_day(db, mode, day, reference_dir=tmp_path, trial_late_alert=True)
        summary = report['versions'][model_version]
        drift = summary['distance_drift']
        assert summary['groups']['all']['matched'] == 0
        assert drift['valid_flights'] == short_count + long_count
        assert drift['alert_status'] == expected_status
        assert drift['min_flights'] == 1_000
        assert drift['psi_limit'] == psi_limit
        assert (drift['psi'] > psi_limit) == (expected_status != 'no_alert')
        print(f"{day}: {drift['valid_flights']} voos, PSI={drift['psi']:.4f}, {expected_status}")

    del reference['late_distance_baseline']
    reference_path.write_text(json.dumps(reference), encoding='utf-8')
    with closing(journal.connect()) as db:
        report = report_flight_day(db, mode, alert_day, reference_dir=tmp_path, trial_late_alert=True)
    drift = report['versions'][model_version]['distance_drift']
    assert drift['alert_status'] == 'missing_distance_reference'
    assert drift['psi'] is None
