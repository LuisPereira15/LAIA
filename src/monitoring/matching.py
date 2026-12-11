"""Associate real labels with flight positions within a single request."""

CLASSES = ('on_time', 'moderate_delay', 'severe_delay')


def flight_id(value: object) -> str | None:
    """Return a trimmed flight ID from a string or integer."""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    return str(value).strip() or None


def _match_by_id(rows, labels):
    """Match an ID-based delivery using the flight positions in the batch."""
    position_by_id = {}
    for position, row in enumerate(rows):
        normalized_id = flight_id(row.get('id'))
        if normalized_id is None:
            continue
        if normalized_id in position_by_id:
            return {}, 'ambiguous'
        position_by_id[normalized_id] = position

    labels_by_position = {}
    for item in labels:
        normalized_id = flight_id(item.get('flight_id'))
        position = position_by_id.get(normalized_id)
        if position is None or position in labels_by_position:
            return {}, 'ambiguous'
        label = item.get('label')
        if label not in CLASSES:
            return {}, 'unverified'
        labels_by_position[position] = label
    return labels_by_position, None


def _match_delivery(rows, labels, ordered):
    """Validate the whole delivery before counting any of its labels."""
    if not isinstance(labels, list) or not labels:
        return {}, 'unverified'

    # A delivery in prediction order needs one valid label per flight.
    if (
        ordered
        and len(labels) == len(rows)
        and all(label in CLASSES for label in labels)
    ):
        return dict(enumerate(labels)), None

    if all(isinstance(item, dict) for item in labels):
        return _match_by_id(rows, labels)
    return {}, 'unverified'


def reconcile(rows, deliveries, ordered):
    """Combine valid deliveries and discard the batch if their labels conflict."""
    matched_labels = {}
    last_error = None
    for delivery in deliveries:
        delivery_matches, error = _match_delivery(rows, delivery.get('labels'), ordered)
        if error is not None:
            last_error = error
            continue

        for position, label in delivery_matches.items():
            if position in matched_labels and matched_labels[position] != label:
                return {}, 'conflict'
            matched_labels[position] = label

    if not matched_labels:
        return {}, last_error or 'pending'

    status = 'matched' if len(matched_labels) == len(rows) else 'pending'
    return matched_labels, status
