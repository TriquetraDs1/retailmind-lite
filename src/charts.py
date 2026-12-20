"""Day 5 (ten sales charts), Day 8 (three churn charts) and the review stage (one chart).

Each title states the finding, so a reader gets the point before studying the chart.

Run from the retailmind folder:   python src/charts.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # save files without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter, PercentFormatter

from questions import WEEKDAYS, load_sales, top_products

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "charts"
BLUE, ORANGE, INK, QUIET, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": QUIET, "xtick.color": QUIET, "ytick.color": QUIET,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
})


def money(value, _=None):
    if abs(value) >= 1e6:
        return f"£{value / 1e6:.1f}M"
    return f"£{value / 1e3:.0f}k" if abs(value) >= 1e3 else f"£{value:.0f}"


def start(title, size=(9, 4.6), grid="y"):
    fig, ax = plt.subplots(figsize=size)
    ax.set_title(title, loc="left", fontsize=13.5, fontweight="bold", pad=14)
    ax.grid(False)
    if grid:
        ax.grid(True, axis=grid)
    return fig, ax


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)


def ranked_bars(data, title, name, label=money):
    """Horizontal bars, biggest on top, with the value written at the end of each bar."""
    data = data.sort_values()
    fig, ax = start(title, size=(9, 0.42 * len(data) + 1.4), grid=None)
    bars = ax.barh([str(i).title() for i in data.index], data.values, color=BLUE, height=0.65)
    ax.bar_label(bars, [label(v) for v in data.values], padding=5, color=INK, fontsize=10)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(0, data.max() * 1.12)
    save(fig, name)


def sales_charts(sales):
    known = sales.dropna(subset=["customer_id"])

    monthly = sales.groupby(sales["invoice_date"].dt.to_period("M"))["revenue"].sum()
    full, partial = monthly.iloc[:-1], monthly.iloc[-2:]
    fig, ax = start("Sales peaked in November in both years")
    x = monthly.index.to_timestamp()
    ax.plot(x[:-1], full.values, color=BLUE, lw=2)
    ax.plot(x[-2:], partial.values, color=BLUE, lw=2, ls=":")
    ax.annotate("Dec 2011 has\nonly 9 days", (x[-1], partial.iloc[-1]), xytext=(-12, -8),
                textcoords="offset points", ha="right", va="top", color=QUIET, fontsize=10)
    for month in ["2010-11", "2011-11"]:
        ax.annotate(money(monthly[month]), (pd.Timestamp(month), monthly[month]), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=10)
    ax.set_ylim(0, monthly.max() * 1.15)
    ax.yaxis.set_major_formatter(FuncFormatter(money))
    ax.set_ylabel("Revenue per month")
    save(fig, "01_monthly_revenue")

    ranked_bars(top_products(sales, "revenue", 10), "The cake stand is the top earner", "02_top_products")
    abroad = sales[sales["country"] != "United Kingdom"].groupby("country")["revenue"].sum().nlargest(10)
    ranked_bars(abroad.rename({"EIRE": "Ireland"}), "Ireland and the Netherlands lead sales outside the UK",
                "03_countries_abroad")

    weekday = sales.groupby(sales["invoice_date"].dt.day_name())["revenue"].sum().reindex(WEEKDAYS).fillna(0)
    fig, ax = start("Thursday earns the most, and Saturday almost nothing", grid=None)
    bars = ax.bar([d[:3] for d in WEEKDAYS], weekday.values, color=BLUE, width=0.6)
    ax.bar_label(bars, [money(v) for v in weekday.values], padding=4, fontsize=10)
    ax.yaxis.set_visible(False)
    ax.spines["left"].set_visible(False)
    save(fig, "04_weekday")

    orders = sales.drop_duplicates("invoice")
    hours = orders.groupby(orders["invoice_date"].dt.hour).size()
    fig, ax = start("Most orders arrive around midday")
    ax.bar(hours.index, hours.values, color=BLUE, width=0.7)
    ax.set_xticks(hours.index)
    ax.set_xlabel("Hour of the day")
    ax.set_ylabel("Number of orders")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    save(fig, "05_hour")

    values = sales.groupby("invoice")["revenue"].sum()
    fig, ax = start("A typical order is about £300, but a few are enormous")
    ax.hist(values, bins=np.geomspace(1, values.max(), 45), color=BLUE, edgecolor="white", lw=0.8)
    ax.set_xscale("log")
    ax.axvline(values.median(), color=INK, lw=1.2, ls="--")
    ax.text(values.median() * 0.9, ax.get_ylim()[1] * 0.97, f"median {money(values.median())}", ha="right", va="top")
    ax.xaxis.set_major_formatter(FuncFormatter(money))
    ax.set_xlabel("Order value (the scale grows 10 times per label)")
    ax.set_ylabel("Number of orders")
    save(fig, "06_order_value")

    spend = known.groupby("customer_id")["revenue"].sum().sort_values(ascending=False)
    share = spend.cumsum() / spend.sum()
    percent = np.arange(1, len(share) + 1) / len(share)
    top10 = share.iloc[round(len(share) * 0.10) - 1]
    fig, ax = start(f"The top 10% of customers bring in {top10:.0%} of known-customer revenue")
    ax.plot(percent, share.values, color=BLUE, lw=2)
    ax.plot([0.10], [top10], "o", color=BLUE, ms=9, mec="white", mew=2)
    ax.annotate(f"10% of customers\n{top10:.0%} of revenue", (0.10, top10), xytext=(14, -10),
                textcoords="offset points", va="top")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Customers, from biggest to smallest spender")
    ax.set_ylabel("Share of revenue")
    ax.set_ylim(0, 1.05)
    save(fig, "07_customer_concentration")

    n_orders = known.groupby("customer_id")["invoice"].nunique()
    groups = pd.cut(n_orders, [0, 1, 2, 5, 10, np.inf], labels=["1", "2", "3-5", "6-10", "11+"]).value_counts(sort=False)
    once = groups.iloc[0] / groups.sum()
    fig, ax = start(f"{once:.0%} of customers ordered only once", grid=None)
    bars = ax.bar(groups.index.astype(str), groups.values, color=BLUE, width=0.6)
    ax.bar_label(bars, [f"{v:,}" for v in groups.values], padding=4, fontsize=10)
    ax.set_xlabel("Number of orders")
    ax.yaxis.set_visible(False)
    ax.spines["left"].set_visible(False)
    save(fig, "08_orders_per_customer")

    grid = orders.assign(day=orders["invoice_date"].dt.day_name(), hour=orders["invoice_date"].dt.hour)
    grid = grid.pivot_table(index="day", columns="hour", values="invoice", aggfunc="count", fill_value=0).reindex(WEEKDAYS)
    fig, ax = start("Orders cluster on weekdays from 10:00 to 15:00", grid=None)
    blues = matplotlib.colors.LinearSegmentedColormap.from_list("blues", ["#f4f9ff", "#84b9f3", "#257de0", "#0e3d7e"])
    sns.heatmap(grid, cmap=blues, linewidths=2, linecolor="white", ax=ax, cbar_kws={"label": "Number of orders"})
    ax.set(xlabel="Hour of the day", ylabel="")
    save(fig, "09_day_hour_heatmap")

    month = known["invoice_date"].dt.to_period("M")
    first = known.groupby("customer_id")["invoice_date"].transform("min").dt.to_period("M")
    kind = np.where(month == first, "First month", "Returning")
    active = known.groupby([month, kind])["customer_id"].nunique().unstack(fill_value=0).iloc[:-1]
    fig, ax = start("Returning customers now make up most of each month")
    x = active.index.strftime("%b\n%Y")
    ax.bar(x, active["Returning"], color=BLUE, width=0.75, label="Returning", edgecolor="white")
    ax.bar(x, active["First month"], bottom=active["Returning"], color=ORANGE, width=0.75,
           label="First seen this month", edgecolor="white")
    ax.set_xticks(range(0, len(x), 3), x[::3])
    ax.set_ylabel("Customers who ordered")
    ax.legend(frameon=False, loc="upper left", ncols=2)
    ax.set_ylim(0, active.sum(axis=1).max() * 1.18)
    save(fig, "10_new_vs_returning")


def churn_charts(results):
    models = pd.DataFrame(results["models"])
    models = models[~models["model"].str.startswith("Baseline")].sort_values("roc_auc")
    fig, ax = start("The models score almost the same on unseen customers", size=(9, 3.6), grid="x")
    for i, row in enumerate(models.itertuples()):
        ax.plot(row.auc_95, [i, i], color=BLUE, lw=2)
        ax.plot(row.roc_auc, i, "o", color=BLUE, ms=9, mec="white", mew=2)
        ax.text(row.auc_95[1] + 0.003, i, f"{row.roc_auc:.3f}", va="center")
    ax.axvline(results["recency_rule_auc"], color=INK, lw=1.2, ls="--")
    ax.text(results["recency_rule_auc"], len(models) - 0.45, " simple recency rule", ha="left", va="bottom", fontsize=10)
    ax.set_yticks(range(len(models)), models["model"])
    ax.set_ylim(-0.5, len(models) - 0.1)
    ax.set_xlim(0.68, 0.805)
    ax.set_xlabel("ROC AUC on test customers, with 95% range (0.5 = guessing, 1 = perfect)")
    save(fig, "11_model_comparison")

    names = {"recency_days": "Days since last order", "n_orders": "Number of orders", "total_spent": "Total spent",
             "avg_order_value": "Average order value", "tenure_days": "Days since first order",
             "n_products": "Different products bought", "orders_last_90d": "Orders, last 90 days",
             "spent_last_90d": "Spent, last 90 days"}
    importance = pd.Series(results["importance"]).rename(names).sort_values()
    fig, ax = start(f"{importance.index[-1]} matters most to the model", size=(9, 4.2), grid="x")
    ax.barh(importance.index, importance.values, color=BLUE, height=0.65)
    ax.set_xlabel("Drop in AUC when this feature is shuffled")
    save(fig, "12_feature_importance")

    bands = pd.DataFrame(results["churn_by_recency"]).T
    fig, ax = start("The longer since the last order, the higher the churn", grid=None)
    bars = ax.bar([f"{i}\n({int(n):,} customers)" for i, n in bands["customers"].items()], bands["rate"], color=BLUE, width=0.6)
    ax.bar_label(bars, [f"{v:.0%}" for v in bands["rate"]], padding=4)
    ax.set_xlabel("Days since last order, on the cutoff day")
    ax.yaxis.set_visible(False)
    ax.spines["left"].set_visible(False)
    save(fig, "13_churn_by_recency")


def review_charts(results):
    words = results["strongest_words"]
    # Positive words have weights below zero, negative words above zero.
    weights = pd.Series({**words["positive"], **words["negative"]}).sort_values(ascending=False)
    fig, ax = start("The words that push a clothing review towards negative or positive", size=(9, 6.6), grid="x")
    colours = [ORANGE if w > 0 else BLUE for w in weights]
    ax.barh(weights.index, weights.values, color=colours, height=0.65)
    ax.axvline(0, color=INK, lw=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("Weight in the model:  below 0 = towards positive,  above 0 = towards negative")
    save(fig, "14_review_words")


if __name__ == "__main__":
    sales_charts(load_sales())
    churn_charts(json.loads((ROOT / "outputs" / "churn_results.json").read_text()))
    review_charts(json.loads((ROOT / "outputs" / "sentiment_results.json").read_text()))
    print(f"Saved {len(list(OUT.glob('*.png')))} charts to outputs/charts")
