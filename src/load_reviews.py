"""Review stage, step 1: load the clothing reviews and clean them.

IMPORTANT: these reviews come from a different shop. The sales data is a UK gift shop;
the reviews are from an anonymous online clothing shop. The two cannot be joined.

Run from the retailmind folder:   python src/load_reviews.py
"""
import html
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ZIP_FILE = ROOT / "data" / "raw" / "womens_clothing_reviews.zip"
REVIEWS_FILE = ROOT / "data" / "processed" / "reviews.parquet"

NEW_NAMES = {
    "Clothing ID": "clothing_id",
    "Age": "age",
    "Title": "title",
    "Review Text": "review",
    "Rating": "rating",
    "Recommended IND": "recommended",
    "Department Name": "department",
    "Class Name": "class_name",
}


def clean_text(text):
    """Make text simple for a word-counting model: small letters, words and spaces only."""
    text = html.unescape(text).lower()         # "&amp;" becomes "&"
    text = text.replace("’", "'")              # curly apostrophe -> plain one
    text = re.sub(r"[^a-z' ]", " ", text)      # keep the ' so "don't" stays one word
    return re.sub(r" +", " ", text).strip()    # many spaces -> one space


def rating_to_sentiment(rating):
    """4-5 stars = positive, 1-2 = negative, 3 = mixed."""
    if rating >= 4:
        return "positive"
    return "negative" if rating <= 2 else "mixed"


def clean_reviews(raw):
    """Keep one copy of every written review, and add the columns the model needs."""
    log = [("Raw rows", len(raw))]
    df = raw.rename(columns=NEW_NAMES)[list(NEW_NAMES.values())]

    df = df.dropna(subset=["review"])
    log.append(("No review text", len(df)))

    # A repeated review could land in both training and test data, which would be cheating.
    df = df.drop_duplicates(subset=["review"])
    log.append(("Repeated review text", len(df)))

    df["title"] = df["title"].fillna("")
    df["text"] = (df["title"] + " " + df["review"]).apply(clean_text)
    df["sentiment"] = df["rating"].apply(rating_to_sentiment)
    return df.reset_index(drop=True), log


def natural_text(reviews):
    """Title + review as the customer wrote them. A transformer can use capitals and full stops,
    so it does not need the heavy cleaning that our word-counting model needs."""
    return (reviews["title"] + ". " + reviews["review"]).str.removeprefix(". ")


if __name__ == "__main__":
    reviews, log = clean_reviews(pd.read_csv(ZIP_FILE))   # Pandas can read a CSV inside a zip
    previous = None
    for step, rows in log:
        removed = "" if previous is None else f"  (removed {previous - rows:,})"
        print(f"{step:<24}{rows:>8,}{removed}")
        previous = rows

    print("\n" + reviews["sentiment"].value_counts().to_string())
    reviews.to_parquet(REVIEWS_FILE, index=False)
    (ROOT / "outputs" / "reviews_cleaning_log.json").write_text(json.dumps(log, indent=2))
