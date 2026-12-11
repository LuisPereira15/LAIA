"""Collect flight counts and performance metrics for monitoring and training references."""

from collections import Counter, defaultdict

import numpy as np

from src.classification_metrics import metrics_from_confusion
from src.monitoring.matching import CLASSES


class GroupMetrics:
    """Count flights and matched results for one airline, airport or the whole batch."""

    def __init__(self):
        self.flights = 0
        class_count = len(CLASSES)
        self.matrix = np.zeros((class_count, class_count), dtype=np.int64)

    def add(self, prediction, truth):
        self.flights += 1
        if truth is None:
            return

        actual_index = CLASSES.index(truth)
        predicted_index = CLASSES.index(prediction)
        self.matrix[actual_index, predicted_index] += 1

    def export(self):
        """Summarise coverage and performance for a group with recorded flights."""
        matched_flights = int(self.matrix.sum())
        f1_macro = None
        severe_recall = None
        if matched_flights:
            metrics, class_metrics = metrics_from_confusion(self.matrix, list(CLASSES))
            f1_macro = metrics['f1_macro']
            severe_delay = class_metrics['severe_delay']
            # Recall needs at least one matched flight with an actual severe delay.
            if severe_delay['support']:
                severe_recall = severe_delay['recall']
        return {
            'flights': self.flights,
            'matched': matched_flights,
            'coverage': matched_flights / self.flights,
            'matrix': self.matrix.tolist(),
            'f1_macro': f1_macro,
            'severe_recall': severe_recall,
        }


class Profile:
    """Track overall, per-origin and per-carrier monitoring statistics."""

    def __init__(self):
        self.inputs = {feature: Counter() for feature in ('origin', 'carrier', 'distance_band')}
        self.groups = defaultdict(GroupMetrics)
        self.fallbacks = 0
        self.imputations = Counter()

    def add(self, row, truth=None):
        """Record a prediction and its true label when available."""
        for feature, counts in self.inputs.items():
            counts[row[feature]] += 1
        self.fallbacks += int(row.get('fallback', False))
        self.imputations.update(row.get('imputed', []))

        group_names = ('all', 'origin/' + row['origin'], 'carrier/' + row['carrier'])
        for group_name in group_names:
            self.groups[group_name].add(row['prediction'], truth)

    def export(self):
        group_metrics = {name: group.export() for name, group in self.groups.items()}
        return {
            'classes': CLASSES,
            'inputs': self.inputs,
            'groups': group_metrics,
            'fallbacks': self.fallbacks,
            'imputations': self.imputations,
        }
