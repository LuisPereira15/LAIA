"""Rules for changes in input distributions and predictive performance."""

MIN_INPUT_FLIGHTS = 200
INPUT_DRIFT_LIMIT = 0.15

MIN_MATCHED_FLIGHTS = 200
MIN_LABEL_COVERAGE = 0.90
GLOBAL_F1_DROP = 0.05
SUBGROUP_F1_DROP = 0.10


def input_alerts(current, reference, min_count=MIN_INPUT_FLIGHTS):
    """Flag changes in the distribution of each input feature."""
    alerts = []
    for feature, observed_counts in current['inputs'].items():
        reference_counts = reference['inputs'][feature]
        observed_total = sum(observed_counts.values())
        reference_total = sum(reference_counts.values())
        if min(observed_total, reference_total) < min_count:
            continue

        categories = set(observed_counts) | set(reference_counts)
        total_variation = sum(
            abs(
                observed_counts.get(category, 0) / observed_total
                - reference_counts.get(category, 0) / reference_total
            )
            for category in categories
        ) / 2
        if total_variation > INPUT_DRIFT_LIMIT:
            alerts.append({
                'kind': 'input_drift',
                'feature': feature,
                'distance': total_variation,
                'flights': observed_total,
            })
    return alerts


def _insufficient_data_reason(current, reference):
    """Return the first unmet requirement for comparing F1."""
    if current['coverage'] < MIN_LABEL_COVERAGE:
        return 'low_coverage'
    if min(current['matched'], reference['matched']) < MIN_MATCHED_FLIGHTS:
        return 'too_few_labelled_flights'
    for profile in (current, reference):
        # Each matrix row counts flights for one true class.
        if not all(sum(row) for row in profile['matrix']):
            return 'missing_class'
    return None


def compare_performance(current_groups, reference_groups):
    """Assess each group independently once enough outcomes are available."""
    comparisons = {}
    for group, current in current_groups.items():
        reference = reference_groups.get(group)
        drop_limit = GLOBAL_F1_DROP if group == 'all' else SUBGROUP_F1_DROP
        comparison = {
            'reference': reference['f1_macro'] if reference else None,
            'current': current['f1_macro'],
            'matched': current['matched'],
            'coverage': current['coverage'],
            'f1_drop': None,
            'f1_drop_limit': drop_limit,
        }
        comparisons[group] = comparison

        if reference is None:
            comparison['status'] = 'missing_reference'
            continue

        reason = _insufficient_data_reason(current, reference)
        if reason is not None:
            comparison.update(status='insufficient_data', reason=reason)
            continue

        # Round before comparing to avoid floating-point noise at the limit.
        f1_drop = round(reference['f1_macro'] - current['f1_macro'], 12)
        comparison.update(f1_drop=f1_drop, status='alert' if f1_drop >= drop_limit else 'no_alert')
    return comparisons
