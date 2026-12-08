"""Aggregate inputs and labelled predictions using the same definitions offline and online."""
import numpy as np
from collections import Counter, defaultdict
from src.classification_metrics import metrics_from_confusion
from src.monitoring.matching import CLASSES


class GroupMetrics:
    """Count flights and matched results for one airline, airport or the whole batch."""

    def __init__(self):
        self.flights = 0
        self.matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)

    def add(self, prediction, truth):
        self.flights += 1
        if truth is not None:
            self.matrix[CLASSES.index(truth), CLASSES.index(prediction)] += 1

    def export(self):
        matched = int(self.matrix.sum())
        f1_macro = None
        severe_recall = None
        if matched:
            metrics, per_class = metrics_from_confusion(self.matrix, list(CLASSES))
            f1_macro = metrics['f1_macro']
            severe = per_class['severe_delay']
            if severe['support']:
                severe_recall = severe['recall']
        return {
            'flights': self.flights,
            'matched': matched,
            'coverage': matched / self.flights,
            'matrix': self.matrix.tolist(),
            'f1_macro': f1_macro,
            'severe_recall': severe_recall,
        }


class Profile:
    def __init__(self):
        self.inputs = {k: Counter() for k in ('origin', 'carrier', 'distance_band')}
        self.groups = defaultdict(GroupMetrics)
        self.fallbacks = 0
        self.imputations = Counter()

    def add(self, row, truth=None):
        for key in self.inputs:
            self.inputs[key][row[key]] += 1
        self.fallbacks += int(row.get('fallback', False))
        self.imputations.update(row.get('imputed', []))
        for key in ('all', 'origin/' + row['origin'], 'carrier/' + row['carrier']):
            self.groups[key].add(row['prediction'], truth)

    def export(self):
        groups = {name: group.export() for name, group in self.groups.items()}
        return {'classes': CLASSES, 'inputs': self.inputs, 'groups': groups, 'fallbacks': self.fallbacks,
                'imputations': self.imputations}
