"""Checks on the review cleaning and the train/test split.

The short sentences here are made up for testing. They are never used to train or score the model.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from load_reviews import clean_reviews, clean_text, rating_to_sentiment
from sentiment import make_model, measure, split_reviews
from try_review import explain


def test_clean_text():
    assert clean_text("I DON'T like it!!\r\nSize 10 &amp; too big") == "i don't like it size too big"
    assert clean_text("don’t") == "don't"


def test_rating_to_sentiment():
    assert [rating_to_sentiment(r) for r in [1, 2, 3, 4, 5]] == [
        "negative", "negative", "mixed", "positive", "positive"]


def test_empty_and_repeated_reviews_are_removed():
    raw = pd.DataFrame({
        "Clothing ID": [1, 1, 2, 3], "Age": [30, 30, 40, 50],
        "Title": ["Nice", "Nice", None, "Bad"],
        "Review Text": ["fits well", "fits well", None, "too tight"],
        "Rating": [5, 5, 4, 1], "Recommended IND": [1, 1, 1, 0],
        "Department Name": ["Tops"] * 4, "Class Name": ["Knits"] * 4})
    reviews, _ = clean_reviews(raw)
    assert reviews["text"].tolist() == ["nice fits well", "bad too tight"]


def test_split_keeps_training_and_test_apart():
    kinds = ["positive"] * 80 + ["negative"] * 20 + ["mixed"] * 10
    reviews = pd.DataFrame({"text": [f"review {i}" for i in range(110)], "sentiment": kinds})
    X_train, X_test, y_train, y_test = split_reviews(reviews)
    assert not set(X_train.index) & set(X_test.index)
    assert len(X_train) + len(X_test) == 100            # the 10 mixed reviews are left out
    assert y_train.mean() == y_test.mean() == 0.20      # same share of negatives in both


def test_model_learns_label_1_as_negative():
    texts = pd.Series(["love this dress", "awful cheap dress"] * 10)
    model = make_model().fit(texts, [0, 1] * 10)
    chance = model.predict_proba(["awful cheap", "love this"])[:, 1]
    assert chance[0] > 0.5 > chance[1]


def test_always_positive_scores_zero_on_negatives():
    y = pd.Series([0] * 9 + [1])
    scores = measure(y, pd.Series([0.0] * 10))
    assert scores["accuracy"] == 0.9 and scores["recall"] == 0 and scores["f1"] == 0


def test_word_pushes_explain_the_answer():
    texts = pd.Series(["love this dress", "awful cheap dress"] * 10)
    model = make_model().fit(texts, [0, 1] * 10)
    chance, pushes = explain(model, "AWFUL dress!")
    total = sum(pushes.values()) + model["logistic"].intercept_[0]
    assert chance > 0.5 and (total > 0)
    assert set(pushes) == {"awful", "dress"}
