# Model and threshold: how they were chosen

The rules were committed before the comparison: [PROTOCOL.md](PROTOCOL.md). Run it again with
`python -m evaluation.compare` (under a minute on 4 cores, needs `data/churn.csv`). Tables are in [results/](results).

## Model

5-fold CV repeated 3 times on the 8,000 training rows, the same folds for everyone, no tuning. The difference is paired,
with a Nadeau-Bengio corrected 95% interval.

| Model | ROC-AUC | Brier | Difference from the model before |
|---|---|---|---|
| **CatBoost (chosen)** | **0.869** | 0.100 | **+0.005** [+0.003, +0.008] |
| HistGradientBoosting (before) | 0.864 | 0.102 | |
| LightGBM | 0.863 | 0.103 | -0.001 [-0.003, +0.001] |
| Random forest | 0.859 | 0.105 | -0.005 [-0.009, -0.001] |
| Logistic regression | 0.763 | 0.136 | -0.101 [-0.112, -0.090] |
| Constant | 0.500 | 0.162 | |

Holdout, 2,000 rows: 0.8729 against 0.8674, difference +0.0055 [+0.0005, +0.0104]. The gain is real and small: the model
family matters much less here than the threshold. Logistic regression is far behind because the effects are not linear:
churn is 28% with one product, 8% with two and 83% with three.

## Threshold

The data has no money in it, so **the costs are my assumption**. `B` is the expected gain from contacting a customer who was
going to leave, `C` is the cost of an offer to one who would have stayed. A contact pays off when `p > C / (B + C)`.
The formula needs honest probabilities: the out-of-fold calibration slope is 1.01 (1 is ideal), so by the protocol it is used.

Holdout, profit per 1,000 customers in units of one needless offer, compared with contacting nobody:

| B : C | Threshold | Contacted | Leavers found | Profit | Profit at 0.5 | Profit, contact everyone | Gain over 0.5 |
|---|---|---|---|---|---|---|---|
| 2 : 1 | 0.333 | 21% | 65% | 189 | 181 | -390 | +8 [-10, +27] |
| **5 : 1 (default)** | **0.167** | 37% | 81% | **625** | 485 | 221 | **+140** [+85, +201] |
| 10 : 1 | 0.091 | 53% | 92% | 1,524 | 993 | 1,239 | +531 [+407, +665] |

- The dearer a lost customer, the more the threshold 0.5 loses. At 2 : 1 the difference is not proven.
- A threshold tuned on out-of-fold profit gives about the same result (628 against 625 at 5 : 1), so there is no reason to
  prefer it to the formula.
- The price of the default: 55% of the contacted customers were not going to leave.

## Where the model is wrong

Holdout, threshold 0.167 ([results/segments_holdout.csv](results/segments_holdout.csv)):

| Segment | Customers | Churn rate | Leavers missed | Loyal customers contacted |
|---|---|---|---|---|
| Two products | 918 | 8% | **56%** (43 of 77) | 9% |
| Age 18-30 | 399 | 6% | 48% (12 of 25) | 9% |
| Age 31-40 | 868 | 11% | 39% (39 of 99) | 18% |
| Age 51-60 | 152 | 59% | 4% (4 of 89) | **60%** |
| Germany | 504 | 30% | 9% (14 of 151) | 44% |

The model misses leavers in the groups where leaving is rare: 43 of the 76 missed customers had two products. In high-risk
groups it contacts most loyal customers too. Small segments give rough numbers.

## Limits

- The model says who is likely to leave, not who will stay because of an offer. That needs an experiment and an uplift model,
  as in [criteo-uplift-targeting](https://github.com/nastkalugi3/criteo-uplift-targeting).
- One gain for every customer. In a real bank it depends on the balance and products.
- No tuning, so other settings could change the order of the boosting models.
- The data has no dates, so stability over time cannot be checked.
- The ROC-AUC of the old model on the holdout was known before the comparison.

Method: the [scikit-learn example on cost-sensitive thresholds](https://scikit-learn.org/stable/auto_examples/model_selection/plot_cost_sensitive_learning.html).
