"""Train and evaluate the detector on the public credit card dataset.

    python3 run_analysis.py

Downloads the data on first run (about 100 MB), splits it, fits the Isolation
Forest on the training rows only, then reports how the detector does on rows it
has never seen.
"""

from __future__ import annotations

import json
from pathlib import Path

from sklearn.model_selection import train_test_split

from src.data import ensure_dataset, load, summarise
from src.evaluate import report
from src.model import train
from src.supervised import train as train_supervised


def main() -> None:
    path = ensure_dataset()
    frame = load(path)
    print("Dataset")
    for key, value in summarise(frame).items():
        print(f"  {key:16s} {value}")

    train_rows, test_rows = train_test_split(
        frame, test_size=0.3, stratify=frame["Class"], random_state=42)
    print(f"\nSplit: {len(train_rows):,} train / {len(test_rows):,} test, "
          f"{int(test_rows['Class'].sum())} frauds in the test rows")

    detector = train(train_rows)
    scores = detector.score(test_rows)
    y_true = test_rows["Class"].to_numpy()

    results = {}
    results["isolation_forest"] = report(y_true, scores >= detector.threshold, scores).as_row()
    results["forest_plus_amount_rule"] = report(y_true, detector.flag(test_rows), scores).as_row()

    # Supervised comparison at the same alert budget. Its threshold comes from
    # out-of-fold predictions on the training rows, never from the test rows.
    supervised = train_supervised(train_rows, budget=0.002)
    sup_scores = supervised.score(test_rows)
    results["supervised_gbm"] = report(y_true, sup_scores >= supervised.threshold, sup_scores).as_row()

    print("\nResults on the held-out rows")
    header = ["detector", "alerts", "frauds_caught", "frauds_missed",
              "false_alarms", "precision", "recall", "f1"]
    print("  " + "  ".join(f"{h:>14s}" for h in header))
    for name, row in results.items():
        print(f"  {name:>14s}  " + "  ".join(f"{row[h]:>14}" for h in header[1:]))

    print("\nRanking quality")
    for name, row in results.items():
        print(f"  {name:22s} average precision {row['average_precision']:.3f}   roc auc {row['roc_auc']:.3f}")

    out = Path("results.json")
    out.write_text(json.dumps({"dataset_rows": int(len(frame)),
                               "test_frauds": int(y_true.sum()),
                               "results": results}, indent=2))
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
