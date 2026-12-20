"""Day 4 + Day 7: turn the raw rows into sales we can trust.

Every rule prints how many rows it removed, so the report can show exactly what happened.

Run from the retailmind folder:   python src/clean.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
COLUMNS = ["invoice", "stock_code", "description", "quantity", "invoice_date",
           "price", "customer_id", "country"]

# Real products start with 5 digits. A few real products use other codes.
# Everything else is postage, bank charges, vouchers, manual corrections, test rows...
PRODUCT_CODE = r"^(?:\d{5}|DCGS|SP1002|PADS)"


def remove_sheet_overlap(df):
    """Both Excel sheets contain 1-9 December 2010. Keep those invoices only once."""
    first, second = sorted(df["source_sheet"].unique())
    invoices_in_second = set(df.loc[df["source_sheet"] == second, "invoice"])
    repeated = (df["source_sheet"] == first) & df["invoice"].isin(invoices_in_second)
    return df[~repeated]


def mark_cancelled_sales(sales, cancellations):
    """Add the date a sale was cancelled, when a cancellation mirrors it exactly.

    A match has the same customer, product, price and quantity, and comes after the sale.
    Each cancellation can cancel one sale only. Partial returns are NOT matched.
    """
    sales = sales.copy()
    sales["cancelled_on"] = pd.NaT
    key = ["customer_id", "stock_code", "price", "quantity"]

    mirror = cancellations.dropna(subset=["customer_id"]).copy()
    mirror["quantity"] = -mirror["quantity"]
    candidates = sales.reset_index(names="row").merge(
        mirror[key].drop_duplicates(), on=key, how="inner")

    open_sales = {}   # key -> list of (date, row) that could still be cancelled
    for record in candidates.sort_values("invoice_date").itertuples():
        k = (record.customer_id, record.stock_code, record.price, record.quantity)
        open_sales.setdefault(k, []).append((record.invoice_date, record.row))

    for record in mirror.sort_values("invoice_date").itertuples():
        k = (record.customer_id, record.stock_code, record.price, record.quantity)
        earlier = [s for s in open_sales.get(k, []) if s[0] <= record.invoice_date]
        if earlier:
            newest = earlier[-1]              # the most recent matching sale
            open_sales[k].remove(newest)
            sales.loc[newest[1], "cancelled_on"] = record.invoice_date
    return sales


def clean(raw):
    log = [("Raw rows", len(raw))]

    def note(step, df):
        log.append((step, len(df)))
        return df

    df = note("Sheets overlapped (1-9 Dec 2010)", remove_sheet_overlap(raw))[COLUMNS]
    df = note("Exact duplicate rows", df.drop_duplicates())
    df = note("Not a product (postage, fees, vouchers)", df[df["stock_code"].str.match(PRODUCT_CODE)])

    is_cancellation = df["invoice"].str.startswith("C")
    cancellations = df[is_cancellation & (df["quantity"] < 0)]
    df = note("Cancellation rows", df[~is_cancellation])
    df = note("Zero or negative quantity or price", df[(df["quantity"] > 0) & (df["price"] > 0)])

    df = df.reset_index(drop=True)
    df["customer_id"] = df["customer_id"].astype("Int64")
    df["description"] = df["description"].str.strip()
    df["revenue"] = df["quantity"] * df["price"]
    cancellations = cancellations.assign(customer_id=cancellations["customer_id"].astype("Int64"))

    history = mark_cancelled_sales(df, cancellations)
    sales = note("Sales later cancelled in full",
                 history[history["cancelled_on"].isna()].drop(columns="cancelled_on"))
    return sales.reset_index(drop=True), history, log


if __name__ == "__main__":
    raw = pd.read_parquet(PROCESSED / "raw.parquet")
    sales, history, log = clean(raw)

    previous = None
    for step, rows in log:
        removed = "" if previous is None else f"  (removed {previous - rows:,})"
        print(f"{step:<42}{rows:>10,}{removed}")
        previous = rows

    sales.to_parquet(PROCESSED / "sales.parquet", index=False)
    history.to_parquet(PROCESSED / "sales_history.parquet", index=False)
    (ROOT / "outputs" / "cleaning_log.json").write_text(json.dumps(log, indent=2))
    cancelled = history.loc[history["cancelled_on"].notna(), "revenue"].sum()
    print(f"\nRevenue kept: {sales['revenue'].sum():,.2f} | cancelled in full: {cancelled:,.2f}")
