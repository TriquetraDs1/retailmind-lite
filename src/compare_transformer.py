"""Review stage, step 3: is a ready-made transformer better than our own small model?

Our model adds up word scores. A transformer reads the words together, so it has a better
chance with sentences like "not bad at all".

The transformer is DistilBERT from Hugging Face (268 MB, Apache 2.0 licence). It learned positive
and negative from MOVIE reviews. We only use it here; we do not train it.

Both models are scored on exactly the same test reviews, so the comparison is fair.

Run from the retailmind folder:   python src/compare_transformer.py
The first run downloads the model if it is not on this computer yet.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import pipeline

from load_reviews import clean_text, natural_text
from sentiment import SEED, f1_interval, measure, split_reviews

ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
REVISION = "714eb0fa89d2f80546fda750413ed43d93601a13"     # the exact version, so results can be repeated
TRICKY = ["Not bad at all", "I wanted to love it, but it looked awful on me",
          "The colour is great but it shrank in the wash", "I have no complaints about this dress"]


def load_transformer():
    device = 0 if torch.cuda.is_available() else -1       # 0 = graphics card, -1 = normal processor
    return pipeline("text-classification", model=MODEL_NAME, revision=REVISION, device=device)


def negative_chance(classifier, texts):
    """Ask the transformer for the chance that each text is negative (0 to 1)."""
    # top_k=None returns both labels. truncation=True cuts any text too long for the model.
    answers = classifier(list(texts), top_k=None, truncation=True, batch_size=32)
    return np.array([next(a["score"] for a in answer if a["label"] == "NEGATIVE") for answer in answers])


def f1_gap_interval(y, p_ours, p_theirs, rounds=1000):
    """Re-draw the same test reviews for both models. If the whole range is on one side of 0,
    the gap is unlikely to be luck. Below 0 means our model is better."""
    rng = np.random.default_rng(SEED)
    y, ours, theirs = np.asarray(y), np.asarray(p_ours) >= 0.5, np.asarray(p_theirs) >= 0.5
    gaps = []
    for _ in range(rounds):
        pick = rng.integers(0, len(y), len(y))
        gaps.append(f1_score(y[pick], theirs[pick]) - f1_score(y[pick], ours[pick]))
    return [float(v) for v in np.percentile(gaps, [2.5, 97.5])]


def main():
    reviews = pd.read_parquet(ROOT / "data" / "processed" / "reviews.parquet")
    _, X_test, _, y_test = split_reviews(reviews)         # same seed, so the same test reviews as before
    test = reviews.loc[X_test.index]

    ours = joblib.load(ROOT / "models" / "sentiment_model.joblib")["model"]
    transformer = load_transformer()
    chances = {"Our model (TF-IDF)": ours.predict_proba(X_test)[:, 1],
               "DistilBERT (ready-made)": negative_chance(transformer, natural_text(test))}

    rows = []
    for name, p in chances.items():
        scores = {k: float(v) for k, v in measure(y_test, p).items()}
        rows.append({"model": name, **scores, "f1_95": f1_interval(y_test, p),
                     "caught": int(((p >= 0.5) & (y_test == 1)).sum()),
                     "false_alarms": int(((p >= 0.5) & (y_test == 0)).sum())})

    p_ours, p_theirs = chances.values()
    tricky = pd.DataFrame({"sentence": TRICKY,
                           "ours": ours.predict_proba([clean_text(t) for t in TRICKY])[:, 1],
                           "transformer": negative_chance(transformer, TRICKY)})
    results = {"transformer": MODEL_NAME, "test": len(test), "test_negative": int(y_test.sum()),
               "models": rows, "f1_gap_95": f1_gap_interval(y_test, p_ours, p_theirs),
               "tricky_sentences": tricky.to_dict("records")}
    (ROOT / "outputs" / "transformer_results.json").write_text(json.dumps(results, indent=2))

    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\nF1 gap (transformer minus ours), 95% range:", np.round(results["f1_gap_95"], 3))
    print("\nChance of being negative:\n" + tricky.round(3).to_string(index=False))

    # Reviews the transformer got wrong and we got right, to see WHY it makes mistakes.
    wrong = test.assign(chance=p_theirs)[((p_theirs >= 0.5) != y_test) & ((p_ours >= 0.5) == y_test)]
    print(f"\nOnly the transformer was wrong on {len(wrong)} reviews. Some examples:")
    for r in wrong.sample(min(6, len(wrong)), random_state=SEED).itertuples():
        print(f"  {r.rating} stars, chance negative {r.chance:.0%}: {r.title!r} {r.review[:260]!r}")


if __name__ == "__main__":
    main()
