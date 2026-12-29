"""Metrics for an alerting model on a very imbalanced problem."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)


@dataclass
class Report:
    alerts: int
    caught: int
    missed: int
    false_alarms: int
    precision: float
    recall: float
    f1: float
    average_precision: float
    roc_auc: float

    def as_row(self) -> dict:
        return {
            "alerts": self.alerts,
            "frauds_caught": self.caught,
            "frauds_missed": self.missed,
            "false_alarms": self.false_alarms,
            "precision": round(self.precision, 3),
            "recall": round(self.recall, 3),
            "f1": round(self.f1, 3),
            "average_precision": round(self.average_precision, 3),
            "roc_auc": round(self.roc_auc, 3),
        }


def report(y_true: np.ndarray, flags: np.ndarray, scores: np.ndarray) -> Report:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, flags.astype(int), average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, flags.astype(int), labels=[0, 1]).ravel()
    return Report(alerts=int(flags.sum()), caught=int(tp), missed=int(fn),
                  false_alarms=int(fp), precision=float(precision),
                  recall=float(recall), f1=float(f1),
                  average_precision=float(average_precision_score(y_true, scores)),
                  roc_auc=float(roc_auc_score(y_true, scores)))
