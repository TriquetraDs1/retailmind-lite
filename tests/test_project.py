"""Small checks on the rules that would silently spoil the results.  Run:  python -m pytest"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from churn import build_dataset
from clean import clean


def row(invoice, qty, date, code="12345", price=2.0, customer=1.0, sheet="Year 2009-2010"):
    return dict(invoice=invoice, stock_code=code, description="THING", quantity=qty,
                invoice_date=pd.Timestamp(date), price=price, customer_id=customer,
                country="United Kingdom", source_sheet=sheet)


def test_cleaning_rules():
    raw = pd.DataFrame([
        row("1", 5, "2010-01-01"),
        row("2", 7, "2010-01-02"), row("C3", -7, "2010-01-05"),          # cancelled later
        row("4", 1, "2010-01-03", code="POST"),                          # postage
        row("5", 1, "2010-01-03", price=0.0),                            # free
        row("C6", -9, "2010-01-01"), row("7", 9, "2010-01-04"),          # cancel came BEFORE the sale
        row("8", 3, "2010-12-02"), row("8", 3, "2010-12-02", sheet="Year 2010-2011"),   # in both sheets
        row("9", 4, "2011-01-01", sheet="Year 2010-2011"),
    ])
    sales, history, _ = clean(raw)
    assert sorted(sales["invoice"]) == ["1", "7", "8", "9"]
    assert history.loc[history["invoice"] == "2", "cancelled_on"].item() == pd.Timestamp("2010-01-05")


def test_one_cancellation_removes_only_one_sale():
    raw = pd.DataFrame([row("1", 5, "2010-01-01"), row("2", 5, "2010-01-02"), row("C3", -5, "2010-01-03"),
                        row("4", 1, "2011-01-01", sheet="Year 2010-2011")])
    sales, _, _ = clean(raw)
    assert sorted(sales["invoice"]) == ["1", "4"]


def make_history(rows):
    df = pd.DataFrame(rows, columns=["invoice", "customer_id", "invoice_date", "revenue", "cancelled_on"])
    df["invoice_date"], df["cancelled_on"] = (
        pd.to_datetime(df[c], format="ISO8601") for c in ["invoice_date", "cancelled_on"])
    return df.assign(stock_code="12345")


def test_features_never_see_the_future():
    cutoff = pd.Timestamp("2011-06-01")
    past = [("1", 1, "2011-05-01", 10.0, None), ("2", 2, "2011-04-01", 20.0, None)]
    future = [("3", 1, "2011-06-15", 999.0, None)]
    X_past, y_past = build_dataset(make_history(past), cutoff)
    X_all, y_all = build_dataset(make_history(past + future), cutoff)
    pd.testing.assert_frame_equal(X_past, X_all)
    assert y_past.tolist() == [1, 1] and y_all.tolist() == [0, 1]

    # A sale cancelled AFTER the cutoff still looked like a normal sale on the cutoff day.
    later = [past[0][:4] + ("2011-07-01",), past[1]]
    pd.testing.assert_frame_equal(X_past, build_dataset(make_history(later), cutoff)[0])


def test_churn_window_is_90_days():
    cutoff = pd.Timestamp("2011-01-01")
    bought = [("1", 1, "2010-12-01", 1.0, None), ("2", 2, "2010-12-01", 1.0, None)]
    after = [("3", 1, "2011-03-31 23:00", 1.0, None), ("4", 2, "2011-04-01", 1.0, None)]
    _, y = build_dataset(make_history(bought + after), cutoff)
    assert y.tolist() == [0, 1]
