# Protocol

Written and committed before the models were compared.

**Data split.** The same stratified 80/20 split as in `train.py` (`random_state=42`). All choices use the 8,000 training
rows; the 2,000 holdout rows are used once at the end. One caveat: the holdout ROC-AUC of the current model (0.8674) was
already published in the README, so the holdout is not new for that one number.

**Models.** Constant, logistic regression, random forest, the current HistGradientBoosting, LightGBM, CatBoost. No tuning:
the boosting models get the same number of trees, learning rate and depth. Metric: ROC-AUC in 5-fold CV repeated 3 times,
on the same folds for all models.

**Rule for the model.** The current model stays unless a rival is better with a 95% interval of the paired difference above
zero (Nadeau-Bengio corrected t-interval, because CV folds overlap). If several are, take the one with the highest mean.

**Costs.** The data has no money in it, so the costs are assumptions, not findings:

- `B`: expected gain from contacting a customer who was going to leave, net of the offer;
- `C`: cost of an offer to a customer who would have stayed.

Contacting a customer with churn probability `p` pays off when `p * B > (1 - p) * C`, that is `p > C / (B + C)`.
The default is `B : C = 5 : 1`, threshold 0.167; 2:1 and 10:1 are reported next to it.

**Rule for the threshold.** The formula needs honest probabilities. If the calibration slope on out-of-fold predictions is
within 0.8 to 1.25, use the formula. Otherwise use the threshold with the highest out-of-fold profit.

**Final check.** Profit on the holdout for: contact nobody, contact everyone, threshold 0.5, the chosen threshold, and the
threshold with the best out-of-fold profit. Intervals: 2,000 bootstrap resamples of customers, paired differences.
