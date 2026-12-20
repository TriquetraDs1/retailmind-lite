"""Review stage, step 8: test the search, then the chatbot, on 20 fixed questions.

Search and answers are scored separately. If the right reviews were not found, no prompt can fix it.

    Search:   of the 5 reviews found, how many really help?  (precision at 5)
              Our meaning search is compared with a plain word-matching search.
    Chatbot:  14 questions have an answer in the reviews, 4 do not, and 2 are tricks.

The judgements in evals/search_judgements.json were written by Claude, an AI, without seeing which
search had found each review. Check some yourself and change any you disagree with.

Run from the retailmind folder:   python src/evaluate.py
"""
import json
import time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from chatbot import answer_question
from llm import MODEL, MissingKey, connect
from load_reviews import clean_text
from search import load_search

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = json.loads((ROOT / "evals" / "chat_questions.json").read_text())


class WordSearch:
    """The simple rival: it scores reviews by the words they share with the question."""

    def __init__(self, reviews):
        self.reviews = reviews
        self.tfidf = TfidfVectorizer(sublinear_tf=True, stop_words="english")
        self.table = self.tfidf.fit_transform(reviews["text"])

    def find(self, question, k=5):
        scores = (self.table @ self.tfidf.transform([clean_text(question)]).T).toarray().ravel()
        return self.reviews.iloc[(-scores).argsort(kind="stable")[:k]]


def precision_at_5(search, judgements):
    """For each question with an answer: the share of the 5 found reviews judged helpful."""
    scores = {}
    for q in QUESTIONS:
        if q["kind"] == "answer":
            judged = judgements[str(q["id"])]
            found = [str(row) for row in search.find(q["question"], 5).index]
            missing = [row for row in found if row not in judged]
            if missing:
                raise SystemExit(f"Question {q['id']}: please judge these new reviews first: {missing}")
            scores[q["id"]] = sum(judged[row] for row in found) / 5
    return scores


def behaved(kind, result):
    """Answer when the reviews can answer; otherwise say so."""
    return result["answered"] == (kind == "answer")


def test_chatbot(client, search):
    rows = []
    for q in QUESTIONS:
        result = answer_question(client, search, q["question"])
        rows.append({**q, **result, "behaved": behaved(q["kind"], result)})
        print(f"{q['id']:>2} {'ok   ' if rows[-1]['behaved'] else 'WRONG'} {q['question']}\n     {result['answer']}")
        time.sleep(12)          # the free plan allows 8,000 tokens a minute
    return rows


if __name__ == "__main__":
    search = load_search()
    judgements = json.loads((ROOT / "evals" / "search_judgements.json").read_text())
    by_meaning = precision_at_5(search, judgements)
    by_words = precision_at_5(WordSearch(search.reviews), judgements)
    report = {"precision_at_5": {"meaning": sum(by_meaning.values()) / len(by_meaning),
                                 "words": sum(by_words.values()) / len(by_words)},
              "per_question": {q: {"meaning": by_meaning[q], "words": by_words[q]} for q in by_meaning}}
    (ROOT / "outputs" / "search_results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    try:
        client = connect()
    except MissingKey as problem:
        raise SystemExit(f"\nSearch tested. The chatbot test needs a key. {problem}")
    rows = test_chatbot(client, search)
    kinds = {k: [r["behaved"] for r in rows if r["kind"] == k] for k in ["answer", "dont_know", "trick"]}
    summary = {k: f"{sum(v)} of {len(v)}" for k, v in kinds.items()}
    (ROOT / "outputs" / "chat_results.json").write_text(
        json.dumps({"model": MODEL, "behaved": summary, "answers": rows}, indent=2))
    print("\nBehaved as it should:", summary)
    print("Now read outputs/chat_results.json: does each cited review really say what the answer claims?")
