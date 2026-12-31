"""Checks for the plain-English churn reasons."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from reasons import ROOT, SENTENCES, count, explain, get_pushes


def test_biggest_pushes_come_first_and_go_to_the_right_side():
    customer = pd.Series({"recency_days": 261, "n_orders": 1, "total_spent": 1182})
    pushes = pd.Series({"recency_days": 0.4, "n_orders": 0.9, "total_spent": -0.2})
    raised, lowered = explain(customer, pushes)
    assert raised == ["1 order in total", "last ordered 261 days ago"]
    assert lowered == ["£1,182 spent in total"]


def test_one_is_singular():
    assert count(1, "day") == "1 day"
    assert count(0, "day") == "0 days"


def test_pushes_add_up_to_the_real_score():
    """If the pushes did not add up to the model's own score, the reasons would be wrong."""
    file = ROOT / "data" / "processed" / "customer_risk.parquet"
    if not file.exists():
        pytest.skip("run src/churn.py first")
    risk = pd.read_parquet(file)
    saved = joblib.load(ROOT / "models" / "churn_model.joblib")
    assert set(saved["features"]) == set(SENTENCES)
    total = get_pushes(saved, risk).sum(axis=1)
    score = np.log(risk["churn_risk"] / (1 - risk["churn_risk"]))     # undo the squeeze to 0-100%
    start = score - total
    assert start.max() - start.min() < 0.001      # everyone has the same starting point
