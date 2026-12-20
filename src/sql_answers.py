"""Day 6: put the sales in a SQLite database and answer five questions with SQL.

The single table is split into four linked tables, so nothing is stored twice:
    customers 1--many invoices 1--many invoice_lines many--1 products

Each SQL answer is compared with the Pandas answer. If they differ, the script stops.

Run from the retailmind folder:   python src/sql_answers.py
"""
import sqlite3
from pathlib import Path

import pandas as pd

from questions import answer_all, load_sales, product_names

ROOT = Path(__file__).resolve().parent.parent
DB_FILE = ROOT / "data" / "processed" / "retail.db"

SCHEMA = """
CREATE TABLE customers (customer_id INTEGER PRIMARY KEY);
CREATE TABLE products  (stock_code TEXT PRIMARY KEY, description TEXT NOT NULL);
CREATE TABLE invoices (
    invoice      TEXT PRIMARY KEY,
    invoice_date TEXT NOT NULL,
    customer_id  INTEGER REFERENCES customers(customer_id),   -- NULL = guest
    country      TEXT NOT NULL
);
CREATE TABLE invoice_lines (
    line_id    INTEGER PRIMARY KEY,
    invoice    TEXT NOT NULL REFERENCES invoices(invoice),
    stock_code TEXT NOT NULL REFERENCES products(stock_code),
    quantity   INTEGER NOT NULL CHECK (quantity > 0),
    price      REAL NOT NULL CHECK (price > 0)
);
"""

INDEXES = """
CREATE INDEX idx_lines_invoice    ON invoice_lines(invoice);
CREATE INDEX idx_lines_product    ON invoice_lines(stock_code);
CREATE INDEX idx_invoice_customer ON invoices(customer_id);
"""

QUERIES = {
    "Total revenue": """
        SELECT SUM(quantity * price) AS revenue
        FROM invoice_lines""",
    "Top 5 products by revenue": """
        SELECT p.description, SUM(l.quantity * l.price) AS revenue
        FROM invoice_lines AS l
        JOIN products AS p ON p.stock_code = l.stock_code
        GROUP BY p.stock_code
        ORDER BY revenue DESC
        LIMIT 5""",
    "Best 3 months": """
        SELECT strftime('%Y-%m', i.invoice_date) AS month, SUM(l.quantity * l.price) AS revenue
        FROM invoice_lines AS l
        JOIN invoices AS i ON i.invoice = l.invoice
        GROUP BY month
        ORDER BY revenue DESC
        LIMIT 3""",
    "Top 5 countries abroad": """
        SELECT i.country, SUM(l.quantity * l.price) AS revenue
        FROM invoice_lines AS l
        JOIN invoices AS i ON i.invoice = l.invoice
        WHERE i.country <> 'United Kingdom'
        GROUP BY i.country
        ORDER BY revenue DESC
        LIMIT 5""",
    "Average invoice value": """
        WITH invoice_totals AS (
            SELECT invoice, SUM(quantity * price) AS total
            FROM invoice_lines
            GROUP BY invoice
        )
        SELECT AVG(total) AS average_invoice
        FROM invoice_totals""",
}


def build_database(sales, db_file=DB_FILE):
    db_file.unlink(missing_ok=True)      # rebuild from scratch every time
    con = sqlite3.connect(db_file)
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)

    pd.DataFrame({"customer_id": sales["customer_id"].dropna().unique()}).to_sql(
        "customers", con, if_exists="append", index=False)
    product_names(sales).reset_index().to_sql("products", con, if_exists="append", index=False)

    # A few invoices span two minutes, so take the first time of each invoice.
    invoices = sales.groupby("invoice", as_index=False).agg(
        invoice_date=("invoice_date", "min"), customer_id=("customer_id", "first"),
        country=("country", "first"))
    invoices["invoice_date"] = invoices["invoice_date"].dt.strftime("%Y-%m-%d %H:%M:%S")
    invoices.to_sql("invoices", con, if_exists="append", index=False)

    sales[["invoice", "stock_code", "quantity", "price"]].to_sql(
        "invoice_lines", con, if_exists="append", index=False)
    con.executescript(INDEXES)
    con.commit()
    return con


def check_against_pandas(results, answers):
    def same(a, b):
        return abs(a - b) < 0.01

    def same_table(df, expected):
        return (list(df.iloc[:, 0]) == list(expected)
                and all(same(a, b) for a, b in zip(df.iloc[:, 1], expected.values())))

    checks = {
        "Total revenue": same(results["Total revenue"].iloc[0, 0], answers["3 total revenue"]),
        "Top 5 products by revenue": same_table(results["Top 5 products by revenue"],
                                                answers["5 top products by revenue"]),
        "Best 3 months": same_table(results["Best 3 months"], answers["7 best months"]),
        "Top 5 countries abroad": same_table(results["Top 5 countries abroad"],
                                             answers["8 top countries abroad"]),
        "Average invoice value": same(results["Average invoice value"].iloc[0, 0],
                                      answers["4 invoice value"]["mean"]),
    }
    wrong = [name for name, ok in checks.items() if not ok]
    if wrong:
        raise SystemExit(f"SQL and Pandas disagree on: {wrong}")


if __name__ == "__main__":
    sales = load_sales()
    con = build_database(sales)
    results = {name: pd.read_sql_query(query, con) for name, query in QUERIES.items()}
    con.close()
    for name, table in results.items():
        print(f"\n{name}\n{table.to_string(index=False)}")
    check_against_pandas(results, answer_all(sales))
    print("\nAll 5 SQL answers match Pandas.")
