"""Review stage, step 6: search the reviews by MEANING, not by matching words.

An embedding model turns a text into 384 numbers, like a position on a map. Texts with a similar
meaning land close together, so "runs small" is near "too tight" although they share no words.
FAISS is a library that quickly finds the nearest positions.

Each review is short (508 characters at most), so one review = one entry. No splitting is needed.

Build the index once from the retailmind folder:   python src/search.py
"""
from pathlib import Path

import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer

from load_reviews import natural_text

ROOT = Path(__file__).resolve().parent.parent
INDEX_FILE = ROOT / "data" / "processed" / "reviews.faiss"
MODEL_NAME = "BAAI/bge-small-en-v1.5"                       # 134 MB, MIT licence
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"       # the exact version
# The makers of this model ask for this line in front of a question (not in front of the reviews).
QUESTION_PREFIX = "Represent this sentence for searching relevant passages: "


class ReviewSearch:
    """Keeps the model, the index and the reviews together, so they are loaded only once."""

    def __init__(self, reviews, model, index):
        if index.ntotal != len(reviews):
            raise ValueError("The index does not match the reviews. Run: python src/search.py")
        self.reviews, self.model, self.index = reviews, model, index

    def find(self, question, k=5):
        """Return the k reviews closest in meaning, nearest first, with a similarity score."""
        position = self.model.encode([QUESTION_PREFIX + question], normalize_embeddings=True)
        scores, rows = self.index.search(position, k)
        return self.reviews.iloc[rows[0]].assign(similarity=scores[0])


def build_index(reviews, model):
    # normalize_embeddings makes every position the same distance from the centre.
    # Then "inner product" (IP) measures how closely two texts point in the same direction.
    positions = model.encode(natural_text(reviews).tolist(), normalize_embeddings=True,
                             batch_size=128, show_progress_bar=False)
    index = faiss.IndexFlatIP(positions.shape[1])        # "Flat" = compare with every review, exactly
    index.add(positions)
    return index


def load_search():
    reviews = pd.read_parquet(ROOT / "data" / "processed" / "reviews.parquet")
    if not INDEX_FILE.exists():
        raise FileNotFoundError("Build the index first: python src/search.py")
    model = SentenceTransformer(MODEL_NAME, revision=REVISION)
    return ReviewSearch(reviews, model, faiss.read_index(str(INDEX_FILE)))


if __name__ == "__main__":
    reviews = pd.read_parquet(ROOT / "data" / "processed" / "reviews.parquet")
    model = SentenceTransformer(MODEL_NAME, revision=REVISION)
    index = build_index(reviews, model)
    faiss.write_index(index, str(INDEX_FILE))
    print(f"Saved {index.ntotal:,} reviews as {index.d} numbers each")

    for question in ["Does it run small?", "Did the colour fade or shrink in the wash?"]:
        print(f"\n{question}")
        for r in ReviewSearch(reviews, model, index).find(question, k=3).itertuples():
            print(f"  {r.similarity:.2f}  {r.rating} stars  {r.title} | {r.review[:150]}")
