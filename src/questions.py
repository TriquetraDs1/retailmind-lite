"""Day 4: ten questions about the shop, answered with Pandas.

Run from the retailmind folder:   python src/questions.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def load_sales():
    return pd.read_parquet(ROOT / "data" / "processed" / "sales.parquet")


def product_names(sales):
    """One name per product code: descriptions vary, so take the most common one."""
    counts = sales.groupby(["stock_code", "description"]).size().reset_index(name="n")
    counts = counts.sort_values(["n", "description"], ascending=[False, True])
    return counts.drop_duplicates("stock_code").set_index("stock_code")["description"]


def top_products(sales, column, n=5):
    totals = sales.groupby("stock_code")[column].sum().nlargest(n)
    return totals.rename(index=product_names(sales))


def answer_all(sales):
    invoice_values = sales.groupby("invoice")["revenue"].sum()
    by_month = sales.groupby(sales["invoice_date"].dt.strftime("%Y-%m"))["revenue"].sum()
    by_weekday = sales.groupby(sales["invoice_date"].dt.day_name())["revenue"].sum()
    abroad = sales[sales["country"] != "United Kingdom"]
    by_customer = (sales.dropna(subset=["customer_id"]).groupby("customer_id")["revenue"].sum()
                   .sort_values(ascending=False))
    top_count = round(len(by_customer) * 0.10)

    return {
        "1 size": {"rows": len(sales), "invoices": sales["invoice"].nunique(),
                   "products": sales["stock_code"].nunique(),
                   "known customers": int(sales["customer_id"].nunique())},
        "2 dates": {"first": str(sales["invoice_date"].min()), "last": str(sales["invoice_date"].max())},
        "3 total revenue": float(sales["revenue"].sum()),
        "4 invoice value": {"mean": float(invoice_values.mean()), "median": float(invoice_values.median())},
        "5 top products by revenue": top_products(sales, "revenue").to_dict(),
        "6 top products by units": top_products(sales, "quantity").to_dict(),
        "7 best months": by_month.nlargest(3).to_dict(),
        "8 top countries abroad": abroad.groupby("country")["revenue"].sum().nlargest(5).to_dict(),
        "9 revenue by weekday": by_weekday.reindex(WEEKDAYS).fillna(0).to_dict(),
        "10 share of top 10% customers": float(by_customer.head(top_count).sum() / by_customer.sum()),
        "extra: share of revenue without customer id":
            float(sales.loc[sales["customer_id"].isna(), "revenue"].sum() / sales["revenue"].sum()),
        "extra: UK share": float(1 - abroad["revenue"].sum() / sales["revenue"].sum()),
    }


if __name__ == "__main__":
    answers = answer_all(load_sales())
    text = json.dumps(answers, indent=2)
    (ROOT / "outputs" / "answers.json").write_text(text)
    print(text)
