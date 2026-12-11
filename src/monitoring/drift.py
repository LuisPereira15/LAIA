"""Compare observed flight distances with fixed intervals learned on training data."""

import numpy as np

PSI_SMOOTHING = 1e-4

LATE_DEPARTURE_START = 2045
LATE_DEPARTURE_END = 2359
DISTANCE_ALERT_MIN_FLIGHTS = 1000
DISTANCE_ALERT_PSI_LIMIT = 0.03


def distance_baseline(distances):
    """Build distance intervals from training deciles and count flights in them."""
    values = np.asarray(distances, dtype=float)
    valid_distances = values[np.isfinite(values) & (values > 0)]
    if len(valid_distances) == 0 or valid_distances.min() == valid_distances.max():
        return None

    deciles = np.quantile(valid_distances, np.arange(1, 10) / 10)
    cut_points = np.unique(deciles).tolist()
    counts = distance_counts(valid_distances, cut_points)
    return {'cut_points': cut_points, 'counts': counts.tolist()}


def distance_counts(distances, cuts):
    """Count flights in each interval, including the open-ended intervals."""
    # A distance equal to a cut point goes into the higher interval.
    interval_indices = np.searchsorted(cuts, distances, side='right')
    return np.bincount(interval_indices, minlength=len(cuts) + 1)


def distance_psi(distances, baseline):
    """Compare the observed and training distance distributions using PSI."""
    flight_count = len(distances)
    result = {'valid_flights': flight_count, 'psi': None}
    if baseline is None:
        return {**result, 'status': 'missing_distance_reference'}
    if flight_count == 0:
        return {**result, 'status': 'no_valid_distances'}

    cut_points = baseline['cut_points']
    reference_counts = np.asarray(baseline['counts'], dtype=float)
    observed_counts = distance_counts(distances, cut_points)

    # Keep empty intervals positive so the log ratio is defined.
    reference_share = reference_counts / reference_counts.sum() + PSI_SMOOTHING
    observed_share = observed_counts / observed_counts.sum() + PSI_SMOOTHING
    share_difference = observed_share - reference_share
    log_share_ratio = np.log(observed_share / reference_share)
    psi = np.sum(share_difference * log_share_ratio)
    return {**result, 'status': 'measured', 'psi': float(psi)}


def late_distance_alert(distances, baseline):
    """Apply the trial alert rule to late departures."""
    measurement = distance_psi(distances, baseline)
    if baseline is None:
        alert_status = 'missing_distance_reference'
    elif measurement['valid_flights'] < DISTANCE_ALERT_MIN_FLIGHTS:
        alert_status = 'insufficient_data'
    elif measurement['psi'] > DISTANCE_ALERT_PSI_LIMIT:
        alert_status = 'alert'
    else:
        alert_status = 'no_alert'
    return {
        **measurement,
        'window': '20:45-23:59',
        'alert_status': alert_status,
        'min_flights': DISTANCE_ALERT_MIN_FLIGHTS,
        'psi_limit': DISTANCE_ALERT_PSI_LIMIT,
    }
