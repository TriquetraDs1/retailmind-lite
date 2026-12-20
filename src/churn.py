"""Days 7 and 8: predict which customers are about to stop buying.

The shop has no "cancel my account" button, so WE must define churn:
    stand on one day (the cutoff). Everything before it is known, everything after is the future.
    churned = 1 if a customer buys nothing in the 90 days from the cutoff.

The golden rule: features may only use data from BEFORE the cutoff.
Using the future by accident is called data leakage, and it makes a model look better than it is.

Run from the retailmind folder:   python src/churn.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
CHURN_DAYS = 90
ACTIVE_DAYS = 365      # only score customers who bought in the year before the cutoff
FEATURES = ["recency_days", "n_orders", "total_spent", "avg_order_value", "tenure_days",
            "n_products", "orders_last_90d", "spent_last_90d"]


def build_dataset(history, cutoff):
    """One row per customer: features from before the cutoff, label from the 90 days after."""
    history = history.dropna(subset=["customer_id"])
    before = history[history["invoice_date"] < cutoff]
    # On the cutoff day we only know about cancellations that had already happened.
    before = before[before["cancelled_on"].isna() | (before["cancelled_on"] >= cutoff)]

    by_customer = before.groupby("customer_id")
    table = pd.DataFrame({
        "recency_days": (cutoff - by_customer["invoice_date"].max()).dt.days,
        "n_orders": by_customer["invoice"].nunique(),
        "total_spent": by_customer["revenue"].sum(),
        "tenure_days": (cutoff - by_customer["invoice_date"].min()).dt.days,
        "n_products": by_customer["stock_code"].nunique(),
    })
    table["avg_order_value"] = table["total_spent"] / table["n_orders"]

    recent = before[before["invoice_date"] >= cutoff - pd.Timedelta(days=90)].groupby("customer_id")
    table["orders_last_90d"] = recent["invoice"].nunique()
    table["spent_last_90d"] = recent["revenue"].sum()
    table = table.fillna({"orders_last_90d": 0, "spent_last_90d": 0})
    table = table[table["recency_days"] < ACTIVE_DAYS]

    end = cutoff + pd.Timedelta(days=CHURN_DAYS)
    after = history[(history["invoice_date"] >= cutoff) & (history["invoice_date"] < end)
                    & history["cancelled_on"].isna()]
    churned = (~table.index.isin(after["customer_id"])).astype(int)
    return table[FEATURES].astype(float), pd.Series(churned, index=table.index, name="churned")


def candidate_models():
    """Each entry: (model, settings to try). Settings are chosen with training data only."""
    logistic = make_pipeline(
        FunctionTransformer(np.log1p, feature_names_out="one-to-one"),  # tame very big spenders
        StandardScaler(), LogisticRegression(max_iter=1000))
    return {
        "Baseline (bigger group)": (DummyClassifier(strategy="most_frequent"), {}),
        "Logistic regression": (logistic, {"logisticregression__C": [0.01, 0.1, 1, 10]}),
        "Decision tree": (
            DecisionTreeClassifier(random_state=SEED),
            {"max_depth": [3, 4, 5, 6], "min_samples_leaf": [10, 30, 60]}),
        "Random forest": (
            RandomForestClassifier(n_estimators=300, random_state=SEED),
            {"max_depth": [4, 6, 8], "min_samples_leaf": [5, 15, 30]}),
        "XGBoost": (
            XGBClassifier(random_state=SEED, n_jobs=1, subsample=0.8, colsample_bytree=0.8),
            {"n_estimators": [100, 250], "max_depth": [2, 3, 4], "learning_rate": [0.03, 0.1]}),
    }


def auc_interval(y, p, rounds=1000):
    """Re-draw the test customers many times to see how much the AUC could wobble."""
    rng = np.random.default_rng(SEED)
    y, p = np.asarray(y), np.asarray(p)
    scores = []
    for _ in range(rounds):
        pick = rng.integers(0, len(y), len(y))
        scores.append(roc_auc_score(y[pick], p[pick]))
    return [float(v) for v in np.percentile(scores, [2.5, 97.5])]


def measure(y, p):
    guess = (p >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y, guess),
            "precision": precision_score(y, guess, zero_division=0),
            "recall": recall_score(y, guess), "f1": f1_score(y, guess),
            "roc_auc": roc_auc_score(y, p)}


def main():
    history = pd.read_parquet(ROOT / "data" / "processed" / "sales_history.parquet")
    last_day = history["invoice_date"].max().normalize()
    cutoff = last_day - pd.Timedelta(days=CHURN_DAYS - 1)
    X, y = build_dataset(history, cutoff)
    print(f"Cutoff {cutoff.date()}: {len(X):,} customers, {y.mean():.1%} churned")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    fitted, rows = {}, []
    for name, (model, grid) in candidate_models().items():
        search = GridSearchCV(model, grid, scoring="roc_auc", cv=folds, n_jobs=4)
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        p = search.predict_proba(X_test)[:, 1]
        rows.append({"model": name, "cv_auc": float(search.best_score_),
                     "cv_std": float(search.cv_results_["std_test_score"][search.best_index_]),
                     **{k: float(v) for k, v in measure(y_test, p).items()},
                     "auc_95": auc_interval(y_test, p), "settings": search.best_params_})

    # A simple rule needs no machine learning: the longer since the last order, the riskier.
    recency_auc = float(roc_auc_score(y_test, X_test["recency_days"]))

    # Choose with cross-validation on TRAINING data. The test set only reports the final score.
    best = max(rows, key=lambda r: r["cv_auc"])
    model = fitted[best["model"]]
    p = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, p >= 0.5).ravel()

    # How much worse does the score get when one feature is shuffled?
    shuffled = permutation_importance(model, X_test, y_test, scoring="roc_auc",
                                      n_repeats=20, random_state=SEED)
    importance = pd.Series(shuffled.importances_mean, FEATURES).sort_values(ascending=False)

    ranked = y_test.iloc[np.argsort(-p)]
    top = round(len(ranked) * 0.20)
    bands = pd.cut(X["recency_days"], [-1, 30, 90, 180, 365],
                   labels=["0-30", "31-90", "91-180", "181-364"])
    by_band = y.groupby(bands, observed=True).agg(["mean", "size"])

    results = {
        "cutoff": str(cutoff.date()), "customers": len(X), "train": len(X_train),
        "test": len(X_test), "churn_rate": float(y.mean()), "models": rows,
        "best_model": best["model"], "recency_rule_auc": recency_auc,
        "confusion": {"true_negative": int(tn), "false_positive": int(fp),
                      "false_negative": int(fn), "true_positive": int(tp)},
        "importance": {k: float(v) for k, v in importance.items()},
        "churn_by_recency": {str(k): {"rate": float(r["mean"]), "customers": int(r["size"])}
                             for k, r in by_band.iterrows()},
        "riskiest_20pct_churn_rate": float(ranked.head(top).mean()),
        "test_churn_rate": float(y_test.mean()),
    }
    (ROOT / "outputs" / "churn_results.json").write_text(json.dumps(results, indent=2))
    joblib.dump({"model": model, "features": FEATURES, "name": best["model"]},
                ROOT / "models" / "churn_model.joblib")

    # Score everyone as of the last day in the data, for the dashboard.
    current, _ = build_dataset(history, last_day + pd.Timedelta(days=1))
    current["churn_risk"] = model.predict_proba(current)[:, 1]
    current.sort_values("churn_risk", ascending=False).to_parquet(
        ROOT / "data" / "processed" / "customer_risk.parquet")

    print(pd.DataFrame(rows).drop(columns="settings").round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in results.items() if k != "models"}, indent=2))


if __name__ == "__main__":
    main()
