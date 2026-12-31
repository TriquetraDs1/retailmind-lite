"""RetailMind Lite app: sales, churn, reviews and the review chatbot.

Run from the retailmind folder:   streamlit run app.py
"""
import json
import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
# Charts are navy, with berry for the one thing to notice. All other colours are in .streamlit/config.toml
NAVY, BERRY = "#27476b", "#a3225a"
QUESTIONS_PER_VISIT = 10      # the free Groq plan allows 100 requests a day, shared by all visitors
EXAMPLES = ["Do any clothes shrink after washing?", "Do buttons fall off?", "What can I wear to the office?"]
sys.path.insert(0, str(ROOT / "src"))

st.set_page_config(page_title="RetailMind Lite", page_icon=":material/storefront:", layout="wide")
# Two small style rules: stop the page stretching too far on a very wide screen,
# and make the small notes darker, because they hold the warnings about each model.
st.html("""<style>
.stMainBlockContainer {max-width: 1120px}
[data-testid="stCaptionContainer"] {opacity: 0.85}
</style>""")


@st.cache_data          # read the file once, then remember it
def load_sales():
    return pd.read_parquet(ROOT / "data" / "processed" / "sales.parquet")


@st.cache_data
def load_risk():
    return pd.read_parquet(ROOT / "data" / "processed" / "customer_risk.parquet")


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "churn_model.joblib")


@st.cache_resource
def load_review_model():
    return joblib.load(ROOT / "models" / "sentiment_model.joblib")["model"]


@st.cache_resource(show_spinner="Loading 22,634 reviews…")
def load_review_search():
    from search import load_search      # imported here because it is slow, and only this page needs it
    return load_search()


def read_output(name):
    """Return a saved result, or None if that script has not been run yet."""
    file = ROOT / "outputs" / name
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else None


def short_money(value):
    if value >= 1e6:
        return f"£{value / 1e6:.2f}M"
    return f"£{value / 1e3:.0f}k" if value >= 1e4 else f"£{value:,.0f}"


def sales_page():
    st.title("What sells, when and where")
    sales = load_sales()
    first, last = sales["invoice_date"].min().date(), sales["invoice_date"].max().date()

    left, right = st.columns(2)
    dates = left.date_input("Dates", (first, last), min_value=first, max_value=last)
    country = right.selectbox("Country", ["All countries"] + sorted(sales["country"].unique()))
    if len(dates) != 2:
        st.info("Pick an end date too.")
        return

    day = sales["invoice_date"].dt.date
    view = sales[(day >= dates[0]) & (day <= dates[1])]
    if country != "All countries":
        view = view[view["country"] == country]
    if view.empty:
        st.warning("No sales match these filters.")
        return

    orders = view["invoice"].nunique()
    cards = st.columns(4)
    cards[0].metric("Revenue", short_money(view["revenue"].sum()))
    cards[1].metric("Orders", f"{orders:,}")
    cards[2].metric("Average order", f"£{view['revenue'].sum() / orders:,.2f}")
    cards[3].metric("Known customers", f"{view['customer_id'].nunique():,}")

    st.subheader("Revenue by month")
    monthly = view.set_index("invoice_date")["revenue"].resample("MS").sum().reset_index()
    best = monthly.loc[monthly["revenue"].idxmax()]
    st.write(f"Best month in this view: **{best['invoice_date']:%B %Y}**, with {short_money(best['revenue'])}.")
    chart = alt.Chart(monthly).encode(
        x=alt.X("invoice_date:T", title=None, axis=alt.Axis(format="%b %Y", labelOverlap=True)),
        y=alt.Y("revenue:Q", title="Revenue (£)"),
        tooltip=[alt.Tooltip("invoice_date:T", format="%b %Y", title="Month"),
                 alt.Tooltip("revenue:Q", format=",.0f", title="Revenue (£)")])
    is_best = alt.datum.revenue == float(best["revenue"])
    st.altair_chart(chart.mark_line(color=NAVY, strokeWidth=2.5)
                    + chart.mark_point(filled=True, opacity=1).encode(
                        color=alt.condition(is_best, alt.value(BERRY), alt.value(NAVY)),
                        size=alt.condition(is_best, alt.value(160), alt.value(40))))
    st.caption("The data ends on 9 December 2011, so that month is incomplete.")

    st.subheader("Top 10 products")
    top = view.groupby("stock_code").agg(product=("description", "first"), revenue=("revenue", "sum"))
    top = top.nlargest(10, "revenue").reset_index()
    st.altair_chart(alt.Chart(top).mark_bar(color=NAVY).encode(
        x=alt.X("revenue:Q", title="Revenue (£)"),
        y=alt.Y("product:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
        tooltip=["product", alt.Tooltip("revenue:Q", format=",.0f", title="Revenue (£)")]))


def churn_page():
    from reasons import explain, get_pushes

    st.title("Customers who may stop buying")
    risk, saved = load_risk(), load_model()
    results = json.loads((ROOT / "outputs" / "churn_results.json").read_text())
    score = next(m for m in results["models"] if m["model"] == results["best_model"])

    st.write("Churn means no order in the next 90 days. Scores are as of 10 December 2011, "
             f"made by the {saved['name']} model.")
    st.write(f"**On customers it had never seen, the model was right {score['accuracy']:.0%} of the time.** "
             "Use it to decide who to contact first, not as a certainty.")
    st.caption("The model learned from the busy autumn season. The months after December are quieter, "
               "so real churn is likely to be higher than these scores suggest.")

    st.subheader("Customers to contact first")
    minimum = st.slider("Only customers who spent at least (£)", 0, 10000, 1000, step=250)
    view = risk[risk["total_spent"] >= minimum].head(50).reset_index()
    pushes = get_pushes(saved, view)
    # The single fact that raised each customer's risk the most.
    raised_only = pushes.clip(lower=0)
    view["reason"] = ["; ".join(explain(view.loc[i], raised_only.loc[i], 1)[0]) for i in view.index]
    view["total_spent"] = view["total_spent"].round().astype(int)
    view["churn_risk"] *= 100           # show 0.79 as 79%
    st.dataframe(view[["customer_id", "churn_risk", "reason", "total_spent", "n_orders", "recency_days"]],
                 hide_index=True, column_config={
        "customer_id": st.column_config.NumberColumn("Customer", format="%d"),
        "churn_risk": st.column_config.ProgressColumn("Churn risk", min_value=0, max_value=100, format="%.0f%%"),
        "total_spent": st.column_config.NumberColumn("Total spent (£)", format="localized"),
        "n_orders": st.column_config.NumberColumn("Orders", format="%d"),
        "recency_days": st.column_config.NumberColumn("Days since last order", format="%d"),
        "reason": st.column_config.TextColumn("Main reason for the risk")})

    st.subheader("Look up one customer")
    customer = st.selectbox("Customer number", sorted(risk.index))
    row = risk.loc[customer]
    cards = st.columns(4)
    cards[0].metric("Churn risk", f"{row['churn_risk']:.0%}")
    cards[1].metric("Days since last order", f"{row['recency_days']:.0f}")
    cards[2].metric("Orders", f"{row['n_orders']:.0f}")
    cards[3].metric("Total spent", f"£{row['total_spent']:,.0f}")

    raised, lowered = explain(row, get_pushes(saved, risk.loc[[customer]]).loc[customer])
    st.write("**Why this score?** The three facts that moved it most:")
    if raised:
        st.write("Raised the risk: " + "; ".join(raised) + ".")
    if lowered:
        st.write("Lowered the risk: " + "; ".join(lowered) + ".")
    st.caption("These reasons explain the model's score. They do not prove why a customer stays or leaves.")


def separate_shop_note():
    st.caption("These reviews come from a different, anonymous online clothing shop. "
               "They are not about the gift shop on the Sales and Churn pages.")


def reviews_page():
    from load_reviews import clean_text

    st.title("What customers say")
    separate_shop_note()

    st.subheader("Check one review")
    text = st.text_area("Review", "The dress is cheap and unflattering, I am returning it", max_chars=2000)
    if text.strip():
        chance = load_review_model().predict_proba([clean_text(text)])[0, 1]
        # Never show a flat 100%: no model is completely certain.
        shown = "over 99%" if chance > 0.99 else f"{chance:.0%}"
        st.metric("Chance the customer is unhappy", shown)
    st.caption("This model adds up word scores, so it can misread a sentence. Try: Not bad at all")

    facts = read_output("review_facts.json")
    if facts:
        st.subheader("What customers complain about")
        st.write(f"Problems found by an LLM in a sample of {facts['reviews']} reviews. One review can have several.")
        problems = pd.DataFrame(facts["problem_counts"].items(), columns=["problem", "reviews"])
        st.altair_chart(alt.Chart(problems).mark_bar(color=NAVY).encode(
            x=alt.X("reviews:Q", title="Number of reviews"), y=alt.Y("problem:N", sort="-x", title=None),
            tooltip=["problem", "reviews"]).properties(height=200))

    summaries = read_output("summaries.json")
    if summaries:
        st.subheader("Summaries of the most reviewed products")
        for product in summaries["products"]:
            with st.expander(f"{product['type']}, product {product['product']}"):
                st.markdown(product["summary"])
                st.caption(f"Written by an LLM from {len(product['reviews'])} random reviews. "
                           "The numbers in brackets are the reviews it used. Some do not support the point, so check them.")
                with st.popover("Read the reviews"):
                    for review in product["reviews"]:
                        st.text(f"[{review['number']}] {review['stars']} stars: {review['text']}")


def show_sources(sources):
    for s in sources:
        with st.expander(f"[{s['number']}] {s['stars']} stars: {s['title'] or 'No title'}"):
            st.text(s["review"])       # st.text shows it as plain text, so a review cannot add links or code


def reply_to(question):
    """Ask the chatbot. If it is unavailable, still show the closest reviews."""
    import groq

    from chatbot import answer_question
    from llm import MissingKey, connect

    search = load_review_search()
    try:
        return answer_question(connect(), search, question)
    except MissingKey:
        reason = "The chatbot has no API key yet."
    except groq.RateLimitError:
        reason = "The free daily or minute limit is used up."
    except (groq.APIError, RuntimeError):
        reason = "The language model did not answer."
    found = search.find(question, 5)
    return {"answer": f"{reason} Here are the reviews closest to your question.", "sources": [
        {"number": n, "stars": int(r.rating), "title": r.title, "review": r.review}
        for n, r in enumerate(found.itertuples(), 1)]}


def chat_page():
    st.title("Ask the reviews")
    separate_shop_note()
    st.caption("Each question is answered on its own, from the 8 closest reviews. Open a source to check the answer.")

    # Streamlit reruns this file after every action. session_state is what it remembers in between.
    history = st.session_state.setdefault("history", [])
    for old in history:
        st.chat_message("user", avatar=":material/person:").text(old["question"])
        with st.chat_message("assistant", avatar=":material/reviews:"):
            st.text(old["answer"])
            show_sources(old["sources"])

    if len(history) >= QUESTIONS_PER_VISIT:
        st.info("You have reached the question limit for this visit.")
        return

    picked = None
    if not history:
        st.write("Pick a question to start, or type your own below. The first answer can take a minute.")
        for example in EXAMPLES:
            if st.button(example, icon=":material/chat:"):
                picked = example
    question = st.chat_input("Ask about fit, fabric, quality or colour", max_chars=300) or picked
    if question and len(question.strip()) >= 3:
        with st.spinner("Reading the reviews…"):
            history.append({"question": question, **reply_to(question)})
        st.rerun()


# Two groups in the side menu, because the two shops are different businesses.
st.navigation({
    "Gift shop": [st.Page(sales_page, title="Sales", icon=":material/bar_chart:", default=True),
                  st.Page(churn_page, title="Churn", icon=":material/group:")],
    "Clothing shop": [st.Page(reviews_page, title="Reviews", icon=":material/reviews:"),
                      st.Page(chat_page, title="Ask the reviews", icon=":material/forum:")],
}).run()
