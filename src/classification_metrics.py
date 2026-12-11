"""Classification metrics shared by training and monitoring."""

import numpy as np


def _divide_or_zero(numerator, denominator, class_count):
    """Keep the per-class result at zero where the denominator is zero."""
    return np.divide(
        numerator, denominator,
        out=np.zeros(class_count),
        where=denominator != 0,
    )


def metrics_from_confusion(cm: np.ndarray, classes: list[str]) -> tuple[dict[str, float], dict[str, dict]]:
    """Return a flat metrics dictionary and a report for each class.

    Rows are actual classes and columns are predicted classes, in the order
    given by `classes`.
    """
    actual_counts = cm.sum(axis=1)
    predicted_counts = cm.sum(axis=0)
    true_positives = cm.diagonal()

    class_count = len(classes)
    precision = _divide_or_zero(true_positives, predicted_counts, class_count)
    recall = _divide_or_zero(true_positives, actual_counts, class_count)
    f1 = _divide_or_zero(2 * precision * recall, precision + recall, class_count)

    total = int(actual_counts.sum())
    if not total:
        raise ValueError('Cannot evaluate an empty partition')
    metrics = {
        'accuracy': float(true_positives.sum() / total),
        'balanced_accuracy': float(recall[actual_counts > 0].mean()),
        'f1_macro': float(f1.mean()),
        'f1_weighted': float(np.dot(f1, actual_counts) / total),
        'precision_weighted': float(np.dot(precision, actual_counts) / total),
        'recall_weighted': float(np.dot(recall, actual_counts) / total),
    }

    report = {}
    for index, label in enumerate(classes):
        class_precision = float(precision[index])
        class_recall = float(recall[index])
        class_f1 = float(f1[index])
        report[label] = {
            'precision': class_precision,
            'recall': class_recall,
            'f1-score': class_f1,
            'support': int(actual_counts[index]),
        }
        metrics[f'precision_{label}'] = class_precision
        metrics[f'recall_{label}'] = class_recall
        metrics[f'f1_{label}'] = class_f1
    return metrics, report
