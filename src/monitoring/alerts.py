"""Rules for changes in input distributions and predictive performance."""

MIN_MATCHED_FLIGHTS = 200
MIN_LABEL_COVERAGE = 0.90
GLOBAL_F1_DROP = 0.05
SUBGROUP_F1_DROP = 0.10


def input_alerts(current, reference, min_count=200):
    result = []
    for key, observed in current['inputs'].items():
        expected = reference['inputs'][key]
        n, base = sum(observed.values()), sum(expected.values())
        if min(n, base) < min_count:
            continue
        tv = sum(abs(observed.get(v, 0)/n - expected.get(v, 0)/base)
                 for v in set(observed) | set(expected)) / 2
        if tv > 0.15:
            result.append({'kind': 'input_drift', 'feature': key, 'distance': tv, 'flights': n})
    return result


def compare_performance(current_groups, reference_groups):
    """Assess each group independently once enough outcomes are available."""
    comparisons = {}
    for name, current in current_groups.items():
        historical = reference_groups.get(name)
        limit = GLOBAL_F1_DROP if name == 'all' else SUBGROUP_F1_DROP
        comparison = {
            'reference': historical['f1_macro'] if historical else None,
            'current': current['f1_macro'],
            'matched': current['matched'],
            'coverage': current['coverage'],
            'f1_drop': None,
            'f1_drop_limit': limit,
        }
        if historical is None:
            comparison['status'] = 'missing_reference'
        elif current['coverage'] < MIN_LABEL_COVERAGE:
            comparison.update(status='insufficient_data', reason='low_coverage')
        elif min(current['matched'], historical['matched']) < MIN_MATCHED_FLIGHTS:
            comparison.update(status='insufficient_data', reason='too_few_labelled_flights')
        elif not all(sum(row) for profile in (current, historical) for row in profile['matrix']):
            comparison.update(status='insufficient_data', reason='missing_class')
        else:
            # Round away floating-point noise at the exact configured boundary.
            drop = round(historical['f1_macro'] - current['f1_macro'], 12)
            comparison.update(f1_drop=drop, status='alert' if drop >= limit else 'no_alert')
        comparisons[name] = comparison
    return comparisons
