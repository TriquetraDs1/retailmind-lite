"""Stage 9: let OTHER PROGRAMS use our models, through web addresses (an API).

The Streamlit app is for people. An API is for programs, such as a shop's own website.
FastAPI checks every input and builds a test page for us at http://127.0.0.1:8000/docs

Run from the retailmind folder:   python -m uvicorn api:app
"""
import sys
from functools import lru_cache
from pathlib import Path

import groq
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from chatbot import MAX_QUESTION, answer_question
from llm import MissingKey, connect
from load_reviews import clean_text
from search import load_search

app = FastAPI(title="RetailMind Lite")

# lru_cache remembers the result, so each big file is loaded once and not for every visitor.
get_search = lru_cache(load_search)
get_client = lru_cache(connect)


@lru_cache
def get_sentiment_model():
    return joblib.load(ROOT / "models" / "sentiment_model.joblib")["model"]


class Review(BaseModel):
    text: str = Field(min_length=3, max_length=2000)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=MAX_QUESTION)


@app.get("/health")
def health():
    """Hosting services call this to check that the program is alive."""
    return {"status": "ok"}


@app.post("/sentiment")
def sentiment(review: Review):
    chance = float(get_sentiment_model().predict_proba([clean_text(review.text)])[0, 1])
    return {"negative_chance": round(chance, 3), "label": "negative" if chance >= 0.5 else "positive"}


@app.post("/ask")
def ask_reviews(question: Question):
    try:
        return answer_question(get_client(), get_search(), question.question)
    except MissingKey:
        raise HTTPException(503, "The chatbot is not set up: no API key.")
    except groq.RateLimitError:
        raise HTTPException(429, "The free limit is used up. Try again later.")
    except (groq.APIError, RuntimeError):
        raise HTTPException(502, "The language model did not answer. Try again.")
    except ValueError as problem:
        raise HTTPException(422, str(problem))
