"""Build the ordered flight records saved with a prediction batch."""

import hashlib
import json
import math
from datetime import date

from src.monitoring.matching import flight_id


def carrier_id(value):
    """Use a positive whole number as the carrier's group key."""
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return 'unknown'
    if number.is_integer() and number > 0:
        return str(int(number))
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
        hhmm = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not hhmm.is_integer():
        return None

    # Keep 2400 as a valid midnight value.
    if hhmm == 2400 or (0 <= hhmm <= 2359 and hhmm % 100 < 60):
        return int(hhmm)
    return None


def input_groups(origin, carrier, distance):
    """Group a flight by origin airport, carrier and distance band."""
    miles = distance_miles(distance)
    if miles is None:
        distance_band = 'unknown'
    elif miles < 500:
        distance_band = '<500'
    elif miles < 1500:
        distance_band = '500-1499'
    else:
        distance_band = '1500+'
    return {
        'origin': str(origin or '').strip().upper() or 'unknown',
        'carrier': carrier_id(carrier),
        'distance_band': distance_band,
    }


def prediction_batch(instances, predictions, fallbacks, imputations, version):
    """Record one row per flight, in the same order as the API response."""
    rows = []
    fingerprint = hashlib.sha256()
    batch_items = zip(instances, predictions, fallbacks, imputations, strict=True)
    for flight, label, used_fallback, imputed_fields in batch_items:
        raw_fields = flight.model_dump(mode='json')
        try:
            flight_day = date.fromisoformat(raw_fields['FL_DATE']).isoformat()
        except (TypeError, ValueError, KeyError):
            flight_day = None

        # Hash the original fields, including extra fields, in flight order.
        raw_json = json.dumps(raw_fields, sort_keys=True)
        fingerprint.update(raw_json.encode() + b'\n')

        distance = flight.DISTANCE
        groups = input_groups(flight.ORIGIN, flight.OP_CARRIER_AIRLINE_ID, distance)
        # A boolean may have a distance band and still count as missing for PSI.
        miles_for_psi = None if isinstance(distance, bool) else distance_miles(distance)
        rows.append({
            **groups,
            'id': flight_id(raw_fields.get('flight_id')),
            'flight_day': flight_day,
            'departure_hhmm': departure_hhmm(flight.CRS_DEP_TIME),
            'distance_miles': miles_for_psi,
            'carrier_code': raw_fields.get('OP_UNIQUE_CARRIER'),
            'prediction': label,
            'fallback': used_fallback,
            'imputed': imputed_fields,
            'raw': raw_fields,
        })
    return {
        'version': str(version),
        'rows': rows,
        'inputs_sha256': fingerprint.hexdigest(),
    }
