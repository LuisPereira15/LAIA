from src.monitoring.matching import reconcile


def test_three_flights():
    rows = [{'id': None}, {'id': None}, {'id': None}]
    incomplete_delivery = {'labels': ['on_time', 'severe_delay']}
    complete_delivery = {'labels': ['on_time', 'moderate_delay', 'severe_delay']}
    conflicting_delivery = {'labels': ['on_time', 'on_time', 'severe_delay']}
    complete_matches = {0: 'on_time', 1: 'moderate_delay', 2: 'severe_delay'}
    deliveries = [incomplete_delivery, complete_delivery, complete_delivery, conflicting_delivery]
    steps = (
        ('1. Sem labels', {}, 'pending'),
        ('2. Chegam duas labels', {}, 'unverified'),
        ('3. Chegam as três labels', complete_matches, 'matched'),
        ('4. Repetem-se as mesmas três', complete_matches, 'matched'),
        ('5. Outra entrega contradiz a segunda label', {}, 'conflict'),
    )

    for delivery_count, (step, expected_matches, expected_status) in enumerate(steps):
        matches, status = reconcile(rows, deliveries[:delivery_count], ordered=True)
        print(f'{step} -> {len(matches)}/3 voos com resultado utilizável ({status})')
        assert (matches, status) == (expected_matches, expected_status), step


def test_invalid_delivery_before_or_after_valid_delivery():
    rows = [{'id': 'a'}, {'id': 'b'}]
    valid_delivery = {'labels': ['on_time', 'severe_delay']}
    expected = ({0: 'on_time', 1: 'severe_delay'}, 'matched')
    invalid_labels = (
        [],
        ['on_time'],
        ['moderate_delay', 'invalid'],
        [{'flight_id': 'unknown', 'label': 'on_time'}],
    )

    for labels in invalid_labels:
        invalid_delivery = {'labels': labels}
        assert reconcile(rows, [invalid_delivery, valid_delivery], ordered=True) == expected
        assert reconcile(rows, [valid_delivery, invalid_delivery], ordered=True) == expected


def test_order_requires_explicit_contract_and_equal_lengths():
    rows = [{'id': None}, {'id': None}]
    complete_delivery = {'labels': ['on_time', 'severe_delay']}
    incomplete_delivery = {'labels': ['on_time']}

    assert reconcile(rows, [complete_delivery], ordered=False) == ({}, 'unverified')

    matches, _ = reconcile(rows, [complete_delivery], ordered=True)
    assert matches == {0: 'on_time', 1: 'severe_delay'}

    matches, _ = reconcile(rows, [incomplete_delivery], ordered=True)
    assert not matches


def test_partial_deliveries_reconcile_by_id_and_conflicts_are_quarantined():
    rows = [{'id': 'a'}, {'id': 'b'}]
    label_for_b = {'labels': [{'flight_id': 'b', 'label': 'on_time'}]}
    label_for_a = {'labels': [{'flight_id': 'a', 'label': 'severe_delay'}]}
    conflicting_label_for_a = {'labels': [{'flight_id': 'a', 'label': 'on_time'}]}

    assert reconcile(rows, [label_for_b], ordered=False) == ({1: 'on_time'}, 'pending')
    assert reconcile(rows, [label_for_b, label_for_a], ordered=False) == (
        {1: 'on_time', 0: 'severe_delay'}, 'matched',
    )
    assert reconcile(rows, [label_for_a, conflicting_label_for_a], ordered=True) == ({}, 'conflict')
