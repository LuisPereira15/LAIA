"""Build the ordered flight records saved with a prediction batch."""
import hashlib
import json
import math
from datetime import date
from src.monitoring.matching import flight_id


def carrier_id(value):
    try:
        number = float(value)
        if number.is_integer() and number > 0:
            return str(int(number))
    except (ValueError, TypeError, OverflowError):
        pass
    return 'unknown'


def distance_miles(value):
    """Keep only positive, finite distances reported for a flight."""
    try:
        miles = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return miles if math.isfinite(miles) and miles > 0 else None


def departure_hhmm(value):
    """Keep the original scheduled departure time if it is valid."""
    if isinstance(value, bool):
        return None
    try:
        time = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if time.is_integer() and (time == 2400 or (0 <= time <= 2359 and time % 100 < 60)):
        return int(time)
    return None


def input_groups(origin, carrier, distance):
    miles = distance_miles(distance)
    distance_bin = 'unknown'
    if miles is not None:
        distance_bin = '<500' if miles < 500 else ('500-1499' if miles < 1500 else '1500+')
    return {'origin': str(origin or '').strip().upper() or 'unknown',
            'carrier': carrier_id(carrier), 'distance_band': distance_bin}


def prediction_batch(instances, predictions, fallbacks, imputations, version):
    """Record one row per flight, in the same order as the API response."""
    rows = []
    fingerprint = hashlib.sha256()
    for flight, label, fallback, missing in zip(instances, predictions, fallbacks, imputations, strict=True):
        raw = flight.model_dump(mode='json')
        try:
            flight_day = date.fromisoformat(raw['FL_DATE']).isoformat()
        except (TypeError, ValueError, KeyError):
            flight_day = None
        # Distinguish changed inputs even if they produce the same predictions.
        fingerprint.update(json.dumps(raw, sort_keys=True).encode() + b'\n')
        rows.append({
            **input_groups(flight.ORIGIN, flight.OP_CARRIER_AIRLINE_ID, flight.DISTANCE),
            'id': flight_id(raw.get('flight_id')),
            'flight_day': flight_day,
            'departure_hhmm': departure_hhmm(flight.CRS_DEP_TIME),
            'distance_miles': None if isinstance(flight.DISTANCE, bool) else distance_miles(flight.DISTANCE),
            'carrier_code': raw.get('OP_UNIQUE_CARRIER'),
            'prediction': label,
            'fallback': fallback,
            'imputed': missing,
            'raw': raw,
        })
    return {'version': str(version), 'rows': rows, 'inputs_sha256': fingerprint.hexdigest()}
