"""Compare models and thresholds by the rules of PROTOCOL.md.

Run from the repository root, about a minute on 4 cores:
    python -m evaluation.compare
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy import optimize, stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from economics import Costs, best_threshold, customer_profit
from train import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    load_data,
    split,
)

log = logging.getLogger("compare")
RESULTS = Path(__file__).resolve().parent / "results"
CURRENT = "HistGradientBoosting (before)"  # the "current model" of the protocol
FOLDS, REPEATS, BOOTSTRAPS = 5, 3, 2000
SCENARIOS = [Costs(2, 1), Costs(5, 1), Costs(10, 1)]


def candidates() -> dict[str, Pipeline]:
    """Unfitted models; preprocessing is inside, so it never sees the validation fold."""
    encode = ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)
    plain = ColumnTransformer([("num", "passthrough", NUMERIC_FEATURES), encode])
    scaled = ColumnTransformer([("num", StandardScaler(), NUMERIC_FEATURES), encode])
    seed = {"random_state": RANDOM_STATE}
    models = {
        CURRENT: (plain, HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_depth=4,
                                                        l2_regularization=1.0, **seed)),
        "Constant": (plain, DummyClassifier(strategy="prior")),
        "Logistic regression": (scaled, LogisticRegression(max_iter=1000)),
        "Random forest": (plain, RandomForestClassifier(400, min_samples_leaf=5, n_jobs=-1, **seed)),
        "LightGBM": (plain, LGBMClassifier(n_estimators=400, learning_rate=0.05, max_depth=4,
                                           reg_lambda=1.0, verbose=-1, n_jobs=4, **seed)),
        "CatBoost": (plain, CatBoostClassifier(iterations=400, learning_rate=0.05, depth=4,
                                               verbose=False, allow_writing_files=False,
                                               thread_count=4, **seed)),
    }
    return {name: Pipeline([("preprocess", clone(pre)), ("model", model)])
            for name, (pre, model) in models.items()}


def corrected_interval(differences: np.ndarray, test_share: float) -> tuple[float, float, float]:
    """Mean paired difference with the Nadeau-Bengio 95% interval for overlapping CV folds."""
    n = len(differences)
    mean = differences.mean()
    error = np.sqrt((1 / n + test_share / (1 - test_share)) * differences.var(ddof=1))
    half = stats.t.ppf(0.975, n - 1) * error
    return float(mean), float(mean - half), float(mean + half)


def compare_models(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Repeated CV of every candidate on the same folds."""
    folds = list(RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS,
                                         random_state=RANDOM_STATE).split(X, y))
    auc, brier = {}, {}
    for name, model in candidates().items():
        scores = []
        for train_rows, valid_rows in folds:
            fitted = clone(model).fit(X.iloc[train_rows], y.iloc[train_rows])
            p = fitted.predict_proba(X.iloc[valid_rows])[:, 1]
            y_valid = y.iloc[valid_rows]
            scores.append((roc_auc_score(y_valid, p), brier_score_loss(y_valid, p)))
        auc[name], brier[name] = np.array(scores).T
        log.info("%s: ROC-AUC %.4f", name, auc[name].mean())
    rows = []
    for name, scores in auc.items():
        diff, low, high = corrected_interval(scores - auc[CURRENT], 1 / FOLDS)
        rows.append({"model": name, "roc_auc": scores.mean(), "fold_sd": scores.std(ddof=1),
                     "brier": brier[name].mean(), "diff": diff, "diff_low": low, "diff_high": high})
    return pd.DataFrame(rows).sort_values("roc_auc", ascending=False, ignore_index=True)


def choose_model(table: pd.DataFrame) -> str:
    """The current model, unless a rival is better with an interval above zero."""
    better = table[table["diff_low"] > 0]
    return CURRENT if better.empty else str(better.loc[better["roc_auc"].idxmax(), "model"])


def auc_gain(y: np.ndarray, p_new: np.ndarray, p_old: np.ndarray) -> list[float]:
    """Paired bootstrap 95% interval of the ROC-AUC difference on the holdout."""
    rng = np.random.default_rng(RANDOM_STATE)
    gains = []
    for _ in range(BOOTSTRAPS):
        rows = rng.integers(0, len(y), len(y))
        gains.append(roc_auc_score(y[rows], p_new[rows]) - roc_auc_score(y[rows], p_old[rows]))
    return np.percentile(gains, [2.5, 97.5]).round(4).tolist()


def calibration_slope(y: np.ndarray, p: np.ndarray) -> float:
    """Slope of a logistic regression of the outcome on the log-odds; 1 means honest probabilities."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    logit, y = np.log(p / (1 - p)), np.asarray(y)

    def log_loss(w: np.ndarray) -> float:
        z = w[0] + w[1] * logit
        return float(np.mean(np.logaddexp(0, z) - y * z))

    return float(optimize.minimize(log_loss, [0.0, 1.0]).x[1])


def check_policies(y: np.ndarray, p: np.ndarray, thresholds: dict[str, float],
                   costs: Costs) -> pd.DataFrame:
    """Profit per 1,000 customers of each threshold and its gain over the threshold 0.5."""
    profit = {name: customer_profit(y, p >= t, costs) for name, t in thresholds.items()}
    rng = np.random.default_rng(RANDOM_STATE)
    samples = rng.integers(0, len(y), (BOOTSTRAPS, len(y)))

    def interval(values: np.ndarray) -> np.ndarray:
        return np.percentile(values[samples].mean(axis=1) * 1000, [2.5, 97.5])

    rows = []
    for name, t in thresholds.items():
        contacted = p >= t
        gain = profit[name] - profit["0.5"]
        low, high = interval(profit[name])
        gain_low, gain_high = interval(gain)
        rows.append({
            "ratio": f"{costs.churner_gain:g}:{costs.needless_offer:g}", "policy": name, "threshold": t,
            "contacted": contacted.mean(), "recall": contacted[y == 1].mean(),
            "precision": y[contacted].mean() if contacted.any() else np.nan,
            "profit": profit[name].mean() * 1000, "profit_low": low, "profit_high": high,
            "gain": gain.mean() * 1000, "gain_low": gain_low, "gain_high": gain_high,
        })
    return pd.DataFrame(rows)


def errors_by_segment(X: pd.DataFrame, y: np.ndarray, p: np.ndarray, threshold: float) -> pd.DataFrame:
    """Where the model misses leaving customers and where it bothers loyal ones."""
    segments = {
        "Age": pd.cut(X["Age"], [17, 30, 40, 50, 60, 100], labels=["18-30", "31-40", "41-50", "51-60", "61+"]),
        "Geography": X["Geography"], "NumOfProducts": X["NumOfProducts"],
        "IsActiveMember": X["IsActiveMember"],
    }
    frame = pd.DataFrame({"y": y, "p": p, "contact": p >= threshold}, index=X.index)
    rows = []
    for feature, values in segments.items():
        for value, part in frame.groupby(values, observed=True):
            left, stayed = part[part["y"] == 1], part[part["y"] == 0]
            rows.append({"feature": feature, "value": value, "customers": len(part), "churned": len(left),
                         "churn_rate": part["y"].mean(), "mean_probability": part["p"].mean(),
                         "missed": (~left["contact"]).sum(),
                         "missed_share": (~left["contact"]).mean() if len(left) else np.nan,
                         "bothered_share": stayed["contact"].mean() if len(stayed) else np.nan})
    return pd.DataFrame(rows)


def main() -> None:
    """Choose on the training part, check once on the holdout, save the tables."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    X_train, X_test, y_train, y_test = split(load_data(Path("data/churn.csv")))

    models = compare_models(X_train, y_train)
    chosen = choose_model(models)
    model = candidates()[chosen]
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(model, X_train, y_train, cv=folds, method="predict_proba")[:, 1]
    slope = calibration_slope(y_train.to_numpy(), oof)
    use_formula = 0.8 <= slope <= 1.25
    log.info("Chosen: %s, calibration slope %.3f, formula: %s", chosen, slope, use_formula)

    p_test = model.fit(X_train, y_train).predict_proba(X_test)[:, 1]
    p_before = candidates()[CURRENT].fit(X_train, y_train).predict_proba(X_test)[:, 1]
    y = y_test.to_numpy()
    tables = []
    for costs in SCENARIOS:
        tuned = best_threshold(y_train, oof, costs)
        tables.append(check_policies(y, p_test, {
            "nobody": np.inf, "everyone": 0.0, "0.5": 0.5,
            "formula": costs.threshold, "tuned": tuned}, costs))
    default = Costs()
    threshold = default.threshold if use_formula else best_threshold(y_train, oof, default)

    RESULTS.mkdir(exist_ok=True)
    models.round(5).to_csv(RESULTS / "models_cv.csv", index=False)
    pd.concat(tables).round(4).to_csv(RESULTS / "policies_holdout.csv", index=False)
    errors_by_segment(X_test, y, p_test, threshold).round(4).to_csv(RESULTS / "segments_holdout.csv",
                                                                      index=False)
    summary = {
        "chosen_model": chosen, "oof_calibration_slope": round(slope, 4), "threshold": round(threshold, 4),
        "threshold_rule": "formula" if use_formula else "tuned",
        "holdout_roc_auc": round(roc_auc_score(y, p_test), 4),
        "holdout_roc_auc_before": round(roc_auc_score(y, p_before), 4),
        "holdout_roc_auc_gain_ci95": auc_gain(y, p_test, p_before),
        "holdout_calibration_slope": round(calibration_slope(y, p_test), 4),
        "holdout_mean_probability": round(float(p_test.mean()), 4),
        "holdout_churn_rate": round(float(y.mean()), 4),
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log.info("%s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
