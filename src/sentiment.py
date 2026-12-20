"""Review stage, step 2: teach a model to spot unhappy clothing reviews.

TF-IDF turns each review into numbers: a word scores high when it appears in this review
but is rare in the others. Logistic regression then learns a weight for every word.

Only about 1 review in 8 is negative. A model that always says "positive" would be right
88% of the time and catch no complaints, so accuracy is misleading here. We judge the model
on the NEGATIVE reviews:
    recall    = of all the truly negative reviews, how many did we catch?
    precision = of the reviews we called negative, how many really were?
    F1        = one score that is high only when both are high

Run from the retailmind folder:   python src/sentiment.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
SEED = 42


def split_reviews(reviews):
    """80% to learn from, 20% locked away for the final score. Label 1 = negative review.

    3-star reviews are mixed, so they have no clear right answer. They are left out here
    and looked at separately at the end.
    """
    clear = reviews[reviews["sentiment"] != "mixed"]
    label = (clear["sentiment"] == "negative").astype(int)
    return train_test_split(clear["text"], label, test_size=0.20, stratify=label, random_state=SEED)


def make_model(class_weight=None):
    """The TF-IDF step is inside the pipeline, so it only ever learns words from training data."""
    return Pipeline([
        # min_df=5: ignore words seen in fewer than 5 reviews. The pattern keeps "don't" whole.
        ("tfidf", TfidfVectorizer(min_df=5, sublinear_tf=True, token_pattern=r"[a-z']{2,}")),
        ("logistic", LogisticRegression(max_iter=2000, class_weight=class_weight)),
    ])


def candidate_models():
    """Each entry: (model, settings to try). Settings are chosen with training data only."""
    settings = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],     # single words, or also pairs like "not flattering"
        "logistic__C": [0.3, 1, 3, 10, 30],         # higher C = trust the training data more
    }
    return {
        "Always says positive": (DummyClassifier(strategy="most_frequent"), {}),
        "Logistic regression": (make_model(), settings),
        # "balanced" makes a mistake on a rare negative review cost more.
        "Logistic regression, balanced": (make_model("balanced"), settings),
    }


def measure(y, p):
    guess = (p >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y, guess),
            "balanced_accuracy": balanced_accuracy_score(y, guess),
            "precision": precision_score(y, guess, zero_division=0),
            "recall": recall_score(y, guess),
            "f1": f1_score(y, guess),
            "average_precision": average_precision_score(y, p)}


def f1_interval(y, p, rounds=1000):
    """Re-draw the test reviews many times to see how much the F1 score could wobble."""
    rng = np.random.default_rng(SEED)
    y, guess = np.asarray(y), (np.asarray(p) >= 0.5).astype(int)
    scores = []
    for _ in range(rounds):
        pick = rng.integers(0, len(y), len(y))
        scores.append(f1_score(y[pick], guess[pick]))
    return [float(v) for v in np.percentile(scores, [2.5, 97.5])]


def strongest_words(model, n=12):
    """The words that push the model hardest towards negative, and towards positive."""
    weights = pd.Series(model["logistic"].coef_[0], model["tfidf"].get_feature_names_out())
    weights = weights.sort_values()
    return {"positive": weights.head(n).round(2).to_dict(),
            "negative": weights.tail(n)[::-1].round(2).to_dict()}


def main():
    reviews = pd.read_parquet(ROOT / "data" / "processed" / "reviews.parquet")
    X_train, X_test, y_train, y_test = split_reviews(reviews)
    print(f"Train {len(X_train):,}, test {len(X_test):,}, negative {y_test.mean():.1%}")
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    fitted, rows = {}, []
    for name, (model, grid) in candidate_models().items():
        search = GridSearchCV(model, grid, scoring="f1", cv=folds, n_jobs=4)
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        p = search.predict_proba(X_test)[:, 1]
        rows.append({"model": name, "cv_f1": float(search.best_score_),
                     **{k: float(v) for k, v in measure(y_test, p).items()},
                     "f1_95": f1_interval(y_test, p), "settings": search.best_params_})

    # Choose with cross-validation on TRAINING data. The test set only reports the final score.
    best = max(rows, key=lambda r: r["cv_f1"])
    model = fitted[best["model"]]
    p = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, p >= 0.5).ravel()

    # The model never saw any 3-star review. What does it make of them?
    mixed = reviews[reviews["sentiment"] == "mixed"]
    mixed_negative = model.predict(mixed["text"])

    results = {
        "reviews": len(reviews), "mixed_left_out": len(mixed),
        "train": len(X_train), "test": len(X_test), "test_negative": int(y_test.sum()),
        "negative_share": float(y_test.mean()), "models": rows, "best_model": best["model"],
        "confusion": {"correct_positives": int(tn), "false_alarms": int(fp),
                      "missed_negatives": int(fn), "caught_negatives": int(tp)},
        "three_star_called_negative": float(mixed_negative.mean()),
        "strongest_words": strongest_words(model),
    }
    (ROOT / "outputs" / "sentiment_results.json").write_text(json.dumps(results, indent=2))
    joblib.dump({"model": model, "name": best["model"]}, ROOT / "models" / "sentiment_model.joblib")

    # Show the most confident mistakes: reading them teaches more than the score does.
    test = reviews.loc[X_test.index].assign(negative_chance=p, label=y_test)
    missed = test[test["label"] == 1].nsmallest(5, "negative_chance")
    alarms = test[test["label"] == 0].nlargest(5, "negative_chance")
    for title, group in [("Missed negatives", missed), ("False alarms", alarms)]:
        print(f"\n{title}")
        for r in group.itertuples():
            print(f"  {r.rating} stars, chance negative {r.negative_chance:.0%}: {r.review[:300]!r}")

    print("\n" + pd.DataFrame(rows).drop(columns="settings").round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in results.items() if k != "models"}, indent=2))
    print("Settings chosen:", best["settings"])


if __name__ == "__main__":
    main()
