"""Try the saved review model on your own sentence.

Run from the retailmind folder:   python src/try_review.py "Not bad at all"
"""
import sys
from pathlib import Path

import joblib

from load_reviews import clean_text

ROOT = Path(__file__).resolve().parent.parent


def explain(model, sentence):
    """Return the chance that the review is negative, and how much each word pushed the answer."""
    text = clean_text(sentence)
    chance = model.predict_proba([text])[0, 1]

    scores = model["tfidf"].transform([text]).toarray()[0]    # one TF-IDF score per known word
    weights = model["logistic"].coef_[0]                      # one learned weight per known word
    words = model["tfidf"].get_feature_names_out()
    pushes = {w: s * weight for w, s, weight in zip(words, scores, weights) if s > 0}
    return chance, pushes


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit('Add a sentence in quotes, like:  python src/try_review.py "Not bad at all"')
    saved = joblib.load(ROOT / "models" / "sentiment_model.joblib")
    chance, pushes = explain(saved["model"], sys.argv[1])

    print(f"Chance this is a negative review: {chance:.1%}\n")
    print("Above 0 pushes towards negative, below 0 towards positive:")
    for word, push in sorted(pushes.items(), key=lambda item: item[1], reverse=True):
        print(f"  {word:<20}{push:+.2f}")
