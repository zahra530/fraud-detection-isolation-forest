"""A supervised detector, for comparison with the unsupervised forest.

Fraud detection usually starts unsupervised because labels are scarce. When
there are labels, a supervised model learns the pattern directly and normally
catches more. The threshold is chosen on the training rows only, by
cross-validation, so the test rows never influence it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

from .model import FEATURES


@dataclass
class SupervisedDetector:
    model: HistGradientBoostingClassifier
    threshold: float

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        """Probability of fraud, from the positive class."""
        return self.model.predict_proba(frame[FEATURES])[:, 1]

    def flag(self, frame: pd.DataFrame) -> np.ndarray:
        return self.score(frame) >= self.threshold


def choose_threshold(scores: np.ndarray, labels: np.ndarray, budget: float) -> float:
    """Top ``budget`` fraction of the training scores."""
    return float(np.quantile(scores, 1 - budget))


def train(frame: pd.DataFrame, budget: float = 0.002, folds: int = 3,
          seed: int = 42) -> SupervisedDetector:
    """Fit on the training rows, choosing the threshold by cross-validation."""
    y = frame["Class"].to_numpy()
    out_of_fold = np.zeros(len(frame))
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fit_idx, score_idx in splitter.split(frame[FEATURES], y):
        fold_model = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.08, class_weight="balanced",
            random_state=seed)
        fold_model.fit(frame[FEATURES].iloc[fit_idx], y[fit_idx])
        out_of_fold[score_idx] = fold_model.predict_proba(frame[FEATURES].iloc[score_idx])[:, 1]

    threshold = choose_threshold(out_of_fold, y, budget)

    final = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.08, class_weight="balanced", random_state=seed)
    final.fit(frame[FEATURES], y)
    return SupervisedDetector(model=final, threshold=threshold)
