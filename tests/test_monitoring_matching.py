from src.monitoring.matching import reconcile

def test_three_flights():
    rows = [{'id': None}, {'id': None}, {'id': None}]
    incomplete = {'labels': ['on_time', 'severe_delay']}
    complete = {'labels': ['on_time', 'moderate_delay', 'severe_delay']}
    conflict = {'labels': ['on_time', 'on_time', 'severe_delay']}
    expected = {0: 'on_time', 1: 'moderate_delay', 2: 'severe_delay'}
    deliveries = []

    def check(step, expected_matches, expected_status):
        matches, status = reconcile(rows, deliveries, ordered=True)
        print(f'{step} -> {len(matches)}/3 voos com resultado utilizável ({status})')
        assert matches == expected_matches
        assert status == expected_status

    check('1. Sem labels', {}, 'pending')
    deliveries.append(incomplete)
    check('2. Chegam duas labels', {}, 'unverified')
    deliveries.append(complete)
    check('3. Chegam as três labels', expected, 'matched')
    deliveries.append(complete)
    check('4. Repetem-se as mesmas três', expected, 'matched')
    deliveries.append(conflict)
    check('5. Outra entrega contradiz a segunda label', {}, 'conflict')


def test_invalid_delivery_before_or_after_valid_delivery():
    rows = [{'id': 'a'}, {'id': 'b'}]
    valid = {'labels': ['on_time', 'severe_delay']}
    expected = ({0: 'on_time', 1: 'severe_delay'}, 'matched')
    for labels in ([], ['on_time'], ['moderate_delay', 'invalid'],
                   [{'flight_id': 'unknown', 'label': 'on_time'}]):
        invalid = {'labels': labels}
        assert reconcile(rows, [invalid, valid], True) == expected
        assert reconcile(rows, [valid, invalid], True) == expected


def test_order_requires_explicit_contract_and_equal_lengths():
    rows = [{'id': None}, {'id': None}]
    delivery = [{'labels': ['on_time', 'severe_delay']}]
    assert reconcile(rows, delivery, False) == ({}, 'unverified')
    assert reconcile(rows, delivery, True)[0] == {0: 'on_time', 1: 'severe_delay'}
    assert not reconcile(rows, [{'labels': ['on_time']}], True)[0]


def test_partial_deliveries_reconcile_by_id_and_conflicts_are_quarantined():
    rows = [{'id': 'a'}, {'id': 'b'}]
    first = {'labels': [{'flight_id': 'b', 'label': 'on_time'}]}
    second = {'labels': [{'flight_id': 'a', 'label': 'severe_delay'}]}
    assert reconcile(rows, [first], False) == ({1: 'on_time'}, 'pending')
    assert reconcile(rows, [first, second], False) == ({1: 'on_time', 0: 'severe_delay'}, 'matched')
    conflict = {'labels': [{'flight_id': 'a', 'label': 'on_time'}]}
    assert reconcile(rows, [second, conflict], True) == ({}, 'conflict')
