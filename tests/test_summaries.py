"""Checks on the summary code. A stand-in plays the LLM, so no key or internet is needed."""
import sys
from pathlib import Path
from types import SimpleNamespace as Thing

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from llm import ask
from summarise import check_citations, make_question, pick_reviews


def stand_in(text, finish="stop"):
    """Behaves like the Groq client, but always gives the same answer."""
    reply = Thing(choices=[Thing(finish_reason=finish, message=Thing(content=text))],
                  usage=Thing(total_tokens=10))
    return Thing(chat=Thing(completions=Thing(create=lambda **settings: reply)))


def test_good_citations_pass():
    assert check_citations("Customers like\n- Soft fabric [1][3]\n- Good colour [2]", how_many=3) == []


def test_bad_citations_are_caught():
    problems = check_citations("- Soft fabric [9]\n- Good colour", how_many=3)
    assert len(problems) == 2
    assert check_citations("I cannot help with that.", how_many=3) == ["No points found"]


def test_question_numbers_the_reviews_of_one_product():
    reviews = pd.DataFrame({"clothing_id": [7, 7, 8], "rating": [5, 2, 4], "title": ["Nice", "", "Other"],
                            "review": ["Fits well.", "Too tight.", "Not this one."]})
    question = make_question(pick_reviews(reviews, product=7))
    assert "[1]" in question and "[2]" in question and "[3]" not in question
    assert "Not this one" not in question


def test_cut_off_answers_are_refused():
    assert ask(stand_in(" fine "), "rules", "question") == ("fine", 10)
    with pytest.raises(RuntimeError):
        ask(stand_in("half an ans", finish="length"), "rules", "question")
