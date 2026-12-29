# How it works, in plain English

*Fraud detection on 284,807 card transactions, 492 of them fraudulent. The code scores each transaction for how unusual it looks, flags the most unusual 0.2%, and reports how many frauds that catches and how many false alarms it creates.*

## Why an Isolation Forest

Most fraud detection is a classification problem, but classification needs labels, and in the real world there are very few. An Isolation Forest does not need any: it builds many random trees that split the data on random features, and a point that gets separated from everything else after only a few splits is unusual. Fraud, being rare and different, tends to be isolated quickly. The score is how quickly.

That is the appeal for a first pass: it works without labels, it is fast, and it gives a ranking rather than a yes or no.

## Why the alert budget comes before the threshold

An anomaly score is a number with no natural cut-off: the top 10 transactions or the top 10,000 could both be "the anomalies". The useful way to choose is to start from capacity. A fraud team can investigate a certain number of alerts a day, so fix that number, take the top that many scores, and measure what was caught. The 0.2% budget here is about 160 alerts out of 85,000 test transactions.

## Why accuracy is the wrong metric

A model that says "not fraud" for every transaction is right 99.8% of the time and catches nothing. So the code reports precision (of the alerts raised, how many were really fraud), recall (of the frauds, how many were caught) and average precision (how well the model ranks frauds above everything else, whatever the threshold).

## Why ROC AUC flatters this problem

ROC AUC of 0.95 looks excellent. But ROC curves count true negatives, and with 85,000 negatives a large number of false positives barely moves the curve. Average precision only looks at the frauds and the ranking above them, and it is much lower here.

## What the numbers say

At the 0.2% budget the forest raises 159 alerts, catches 38 of 148 frauds, and 121 of those alerts are false. Three in four alerts are wrong and three in four frauds are missed.

That is why there is a second model in the repo. A supervised gradient-boosting model, given the same features and trained on the labelled frauds in the training rows, catches 122 of the 148 frauds at the same alert budget, with 60 false alarms: two in three alerts are real. Average precision goes from 0.137 to 0.731.

The difference is mostly the labels, not the algorithm. The forest never sees a fraud label; the supervised model learns from the 344 labelled frauds in the training rows. The forest is what you use when nobody has labelled anything yet.

The amount rule was an attempt to add signal the forest might miss, since very large transactions are worth a look. Measured, it added 44 false alarms and caught no extra frauds, because the forest already ranked those transactions highly. A rule that adds noise is worse than no rule.

## The change that would alter the result most

The random split is generous for both models. In production you train on the past and score the future, and fraud patterns drift. Sorting by the `Time` column and testing on the second day would give lower, more believable numbers, and it is the first thing worth changing.
