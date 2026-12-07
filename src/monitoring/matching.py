"""Associate real labels with flight positions within a single request."""

CLASSES = ('on_time', 'moderate_delay', 'severe_delay')

def flight_id(value):
    if isinstance(value, (str, int)) and not isinstance(value, bool):
        return str(value).strip() or None
    return None


def _match_by_id(rows, labels):
    """A partial delivery is safe only when each ID identifies one flight."""
    positions = {}
    for position, row in enumerate(rows):
        key = flight_id(row.get('id'))
        if key is None:
            continue
        if key in positions:
            return {}, 'ambiguous'
        positions[key] = position

    matches = {}
    for item in labels:
        position = positions.get(flight_id(item.get('flight_id')))
        if position is None or position in matches:
            return {}, 'ambiguous'
        if item.get('label') not in CLASSES:
            return {}, 'unverified'
        matches[position] = item['label']
    return matches, None


def _match_delivery(rows, labels, ordered):
    """Validate the whole delivery before counting any of its labels."""
    if not isinstance(labels, list) or not labels:
        return {}, 'unverified'

    # The evaluator sends one class per flight, in prediction order.
    if ordered and len(labels) == len(rows) and all(label in CLASSES for label in labels):
        return dict(enumerate(labels)), None

    # Optional format with an explicit ID for each label.
    if all(isinstance(item, dict) for item in labels):
        return _match_by_id(rows, labels)
    return {}, 'unverified'


def reconcile(rows, deliveries, ordered):
    """Combine valid deliveries. Conflicting results exclude the entire batch."""
    matched = {}
    status = 'pending'
    for delivery in deliveries:
        incoming, error = _match_delivery(rows, delivery.get('labels'), ordered)
        if error:
            status = error
            continue

        for position, label in incoming.items():
            if position in matched and matched[position] != label:
                return {}, 'conflict'
            matched[position] = label

    if not matched:
        return {}, status
    if len(matched) == len(rows):
        return matched, 'matched'
    return matched, 'pending'
