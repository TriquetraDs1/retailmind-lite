"""Day 4, step 1: read the big Excel file ONCE and save it in a faster format.

Reading a million Excel rows takes a minute or more. Parquet takes about a second,
so every later script reads the Parquet file instead.

Run from the retailmind folder:   python src/load_raw.py
"""
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ZIP_FILE = ROOT / "data" / "raw" / "online_retail_ii.zip"
RAW_FILE = ROOT / "data" / "processed" / "raw.parquet"

NEW_NAMES = {
    "Invoice": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "price",
    "Customer ID": "customer_id",
    "Country": "country",
}


def load_raw():
    with zipfile.ZipFile(ZIP_FILE) as z, z.open("online_retail_II.xlsx") as f:
        # sheet_name=None reads every sheet into a dictionary {sheet name: DataFrame}
        sheets = pd.read_excel(
            f, sheet_name=None, dtype={"Invoice": str, "StockCode": str, "Description": str}
        )
    parts = []
    for name, df in sheets.items():
        print(f"{name}: {len(df):,} rows, {df['InvoiceDate'].min()} to {df['InvoiceDate'].max()}")
        parts.append(df.rename(columns=NEW_NAMES).assign(source_sheet=name))
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    raw = load_raw()
    raw.to_parquet(RAW_FILE, index=False)
    print(f"Saved {len(raw):,} rows to {RAW_FILE.relative_to(ROOT)}")
