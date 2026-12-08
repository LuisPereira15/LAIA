"""Compare observed flight distances with fixed intervals learned on training data."""
import numpy as np
LATE_DEPARTURE_START = 2045
LATE_DEPARTURE_END = 2359
DISTANCE_ALERT_MIN_FLIGHTS = 1000
DISTANCE_ALERT_PSI_LIMIT = 0.03

def distance_baseline(distances):
    """Save decile boundaries and training counts without storing individual flights."""
    values = np.asarray(distances, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if len(values) == 0 or values.min() == values.max():
        return None

    cuts = np.unique(np.quantile(values, np.arange(1, 10) / 10)).tolist()
    return {'cut_points': cuts, 'counts': distance_counts(values, cuts).tolist()}


def distance_counts(distances, cuts):
    # Open-ended outer intervals also count distances outside the training range.
    interval = np.searchsorted(cuts, distances, side='right')
    return np.bincount(interval, minlength=len(cuts) + 1)


def distance_psi(distances, baseline):
    """Measure a change in distance mix before outcome labels arrive."""
    result = {'valid_flights': len(distances), 'psi': None}
    if baseline is None:
        return {**result, 'status': 'missing_distance_reference'}
    if len(distances) == 0:
        return {**result, 'status': 'no_valid_distances'}

    cuts = baseline['cut_points']
    historical = np.asarray(baseline['counts'], dtype=float)
    observed = distance_counts(distances, cuts)
    # As in the exercise, add a small constant to avoid log(0) for empty intervals.
    reference_share = historical / historical.sum() + 1e-4
    observed_share = observed / observed.sum() + 1e-4
    psi = np.sum((observed_share - reference_share) * np.log(observed_share / reference_share))
    return {**result, 'status': 'measured', 'psi': float(psi)}


def late_distance_alert(distances, baseline):
    """Evaluate the trial alert against the late departure baseline."""
    result = distance_psi(distances, baseline)
    if baseline is None:
        alert_status = 'missing_distance_reference'
    elif result['valid_flights'] < DISTANCE_ALERT_MIN_FLIGHTS:
        alert_status = 'insufficient_data'
    elif result['psi'] > DISTANCE_ALERT_PSI_LIMIT:
        alert_status = 'alert'
    else:
        alert_status = 'no_alert'
    return {
        **result,
        'window': '20:45-23:59',
        'alert_status': alert_status,
        'min_flights': DISTANCE_ALERT_MIN_FLIGHTS,
        'psi_limit': DISTANCE_ALERT_PSI_LIMIT,
    }
