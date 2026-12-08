"""Classification metrics shared by training and monitoring."""
import numpy as np


def metrics_from_confusion(cm: np.ndarray, classes: list[str]) -> tuple[dict[str, float], dict[str, dict]]:
    """Compute global and per-class metrics from a confusion matrix.

    Returns a flat metrics dict (for MLflow) and a classification report dict.
    """
    support = cm.sum(axis=1)       # true rows per class
    predicted = cm.sum(axis=0)     # predicted columns per class
    tp = cm.diagonal()
    # Divide safely: a class never predicted / never present scores 0 instead of NaN.
    precision = np.divide(tp, predicted, out=np.zeros(len(classes)), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros(len(classes)), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(len(classes)), where=precision + recall != 0)

    total = int(support.sum())
    if not total:
        raise ValueError('Cannot evaluate an empty partition')
    metrics = {
        'accuracy': float(tp.sum() / total),
        'balanced_accuracy': float(recall[support > 0].mean()),
        'f1_macro': float(f1.mean()),
        'f1_weighted': float(np.dot(f1, support) / total),
        'precision_weighted': float(np.dot(precision, support) / total),
        'recall_weighted': float(np.dot(recall, support) / total),
    }
    report = {}
    for i, cls in enumerate(classes):
        report[cls] = {'precision': float(precision[i]), 'recall': float(recall[i]),
                       'f1-score': float(f1[i]), 'support': int(support[i])}
        for metric, values in [('precision', precision), ('recall', recall), ('f1', f1)]:
            metrics[f'{metric}_{cls}'] = float(values[i])
    return metrics, report
