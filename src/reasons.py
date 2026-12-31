"""Say in plain words why the churn model gave a customer their score.

XGBoost can split one score into a push from each fact about the customer:
    a push above 0 raised the risk, a push below 0 lowered it.
We turn the biggest pushes into short sentences. No language model is needed, so nothing is made up.

A reason explains the MODEL. It does not prove why a customer really left.

Run from the retailmind folder:   python src/reasons.py
"""
from pathlib import Path

import joblib
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent


def count(number, word):
    """1 order, 2 orders."""
    return f"{number:,.0f} {word}" + ("" if round(number) == 1 else "s")


# How to say each fact in words.
SENTENCES = {
    "recency_days": lambda v: f"last ordered {count(v, 'day')} ago",
    "n_orders": lambda v: f"{count(v, 'order')} in total",
    "total_spent": lambda v: f"£{v:,.0f} spent in total",
    "avg_order_value": lambda v: f"£{v:,.0f} spent per order on average",
    "tenure_days": lambda v: f"first ordered {count(v, 'day')} ago",
    "n_products": lambda v: f"{count(v, 'different product')} bought",
    "orders_last_90d": lambda v: f"{count(v, 'order')} in the last 90 days",
    "spent_last_90d": lambda v: f"£{v:,.0f} spent in the last 90 days",
}


def get_pushes(saved, customers):
    """One row per customer, one column per fact: how far that fact pushed the score."""
    facts = customers[saved["features"]]
    table = xgb.DMatrix(facts, feature_names=saved["features"])
    pushes = saved["model"].get_booster().predict(table, pred_contribs=True)
    # The last column is the model's starting point, the same for everyone, so leave it out.
    return pd.DataFrame(pushes[:, :-1], index=facts.index, columns=saved["features"])


def explain(customer, pushes, how_many=3):
    """Return two lists of sentences, biggest push first: what raised the risk, what lowered it."""
    biggest = pushes.abs().nlargest(how_many).index
    raised = [SENTENCES[fact](customer[fact]) for fact in biggest if pushes[fact] > 0]
    lowered = [SENTENCES[fact](customer[fact]) for fact in biggest if pushes[fact] < 0]
    return raised, lowered


if __name__ == "__main__":
    risk = pd.read_parquet(ROOT / "data" / "processed" / "customer_risk.parquet")
    saved = joblib.load(ROOT / "models" / "churn_model.joblib")
    chosen = risk.loc[[12818, 12347]]
    pushes = get_pushes(saved, chosen)
    for number, customer in chosen.iterrows():
        raised, lowered = explain(customer, pushes.loc[number])
        print(f"\nCustomer {number}: {customer['churn_risk']:.0%} churn risk")
        print("  Raised the risk: ", "; ".join(raised) or "none of the top 3")
        print("  Lowered the risk:", "; ".join(lowered) or "none of the top 3")
        print(pushes.loc[number].round(2).to_string())
