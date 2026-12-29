# Transaction fraud detection: Isolation Forest plus rules

Python code that flags unusual card transactions. An Isolation Forest scores every transaction for how easy it is to isolate from the rest, a rule layer adds high-value transactions, and the evaluation reports what a fraud team would actually care about: how many frauds are caught, how many false alarms they have to work through, and the precision and recall at a fixed alert budget.

The dataset is heavily imbalanced (0.17% fraud), which is the whole point: accuracy is meaningless here, so the code reports precision, recall and average precision instead.

## The data

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), the public dataset published by the Machine Learning Group at Université Libre de Bruxelles (ULB): 284,807 transactions made by European cardholders over two days in September 2013, 492 of them fraudulent. Features V1 to V28 are the output of a PCA transformation, so they are anonymised; `Time` is seconds since the first transaction and `Amount` is in euros.

The data is not in this repository (it is about 150 MB). `src/data.py` downloads it on first run, and the README of the original Kaggle page carries the citation and licence terms.

**This is a public dataset used for this project, not the data from the original coursework project, which is not published.** Anything measured below belongs to this dataset.

## How it works

1. **Split** 70/30, stratified on the fraud label, fixed seed. The forest is fitted on the training rows only.
2. **Score** with `IsolationForest` (200 trees). A transaction that is easy to isolate from its neighbours is unusual, and unusual is the signal.
3. **Threshold** at a fixed alert budget: flag the top 0.2% of scores. A fraud team can only work so many alerts a day, so the budget comes first and the threshold follows.
4. **Rule layer** adds transactions in the top 0.1% by amount, which the forest can miss because it works on all 30 features at once.
5. **Compare with a supervised model** (gradient boosting on the same features, class-weighted). Its alert threshold is chosen from out-of-fold predictions on the training rows only, so the held-out rows never influence the threshold.
6. **Evaluate** on the held-out 30%: alerts raised, frauds caught, frauds missed, false alarms, precision, recall, F1, average precision and ROC AUC.

## Results on the held-out rows

199,364 training rows and 85,443 test rows, with 148 frauds in the test set.

| Detector | Alerts | Frauds caught | Frauds missed | False alarms | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Isolation Forest | 159 | 38 | 110 | 121 | 0.239 | 0.257 | 0.248 |
| Forest + amount rule | 203 | 38 | 110 | 165 | 0.187 | 0.257 | 0.217 |
| Supervised gradient boosting | 182 | 122 | 26 | 60 | 0.670 | 0.824 | 0.739 |

Average precision: 0.137 for the forest, 0.731 for the supervised model. ROC AUC: 0.946 and 0.962.

What that means in plain terms. At a budget of about 160 to 180 alerts out of 85,000 transactions, the unsupervised forest catches a quarter of the frauds and three in four of its alerts are wrong. The supervised model, at the same budget, catches 122 of 148 frauds and about two in three of its alerts are right.

Why the gap is that large, and what it really means:
- **Labels change everything.** The forest never sees a single fraud label; the supervised model learns from 344 labelled frauds in the training rows. That is the honest reason for the difference, not a better algorithm.
- **The split flatters both.** A random split lets the supervised model see the same two days of transactions it is tested on. In production you train on the past and score the future, so expect lower numbers; a time-based split is the first thing to change.
- **No threshold tuning on the test rows.** The supervised threshold comes from out-of-fold predictions on the training data only, so the test rows play no part in choosing it.
- **The amount rule earns its place only if it catches something the forest misses.** Here it does not: it adds 44 false alarms and no extra frauds.

## Run it

```bash
pip install -r requirements.txt
python3 run_analysis.py     # downloads the data on first run, prints the table, writes results.json
python3 -m unittest discover -s tests
```

The six unit tests run on a small synthetic frame, so they need no download.

## What I would do next

- Use the time column properly: sort by time, train on the first day, test on the second. That is closer to production than a random split and will lower both sets of numbers.
- Report precision and recall across several alert budgets, so a team can pick the one matching its capacity, instead of a single operating point.
- Drop the amount rule unless it is shown to add recall at the chosen budget.
- If labels are scarce in the real setting, treat the forest as the cold-start model and the supervised model as what takes over once frauds have been labelled.

## What is in here

| Path | What it does |
| --- | --- |
| `src/data.py` | downloads the dataset, loads it, checks the shape, prints a summary |
| `src/model.py` | the Isolation Forest, the threshold, the amount rule |
| `src/supervised.py` | the gradient-boosting comparison, with its threshold from out-of-fold training predictions |
| `src/evaluate.py` | precision, recall, F1, average precision, ROC AUC, confusion counts |
| `run_analysis.py` | the whole thing end to end, with the table above |
| `tests/` | six unit tests on a synthetic frame |
