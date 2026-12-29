"""The detector: an Isolation Forest, with a rule layer on top."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


@dataclass
class Detector:
    forest: IsolationForest
    threshold: float
    amount_rule: float

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        """Higher means more anomalous."""
        return -self.forest.score_samples(frame[FEATURES])

    def flag(self, frame: pd.DataFrame) -> np.ndarray:
        """Isolation Forest flag OR the amount rule."""
        by_model = self.score(frame) >= self.threshold
        by_rule = frame["Amount"].to_numpy() >= self.amount_rule
        return by_model | by_rule


def train(frame: pd.DataFrame, contamination: float = 0.002,
          amount_quantile: float = 0.999, seed: int = 42) -> Detector:
    """Fit the forest, and set the amount rule from the same training rows."""
    forest = IsolationForest(n_estimators=200, max_samples="auto",
                             contamination=contamination, random_state=seed,
                             n_jobs=-1)
    forest.fit(frame[FEATURES])
    scores = -forest.score_samples(frame[FEATURES])
    threshold = float(np.quantile(scores, 1 - contamination))
    amount_rule = float(frame["Amount"].quantile(amount_quantile))
    return Detector(forest=forest, threshold=threshold, amount_rule=amount_rule)
