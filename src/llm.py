"""One small place that talks to the LLM (a large language model, run by Groq).

Every other file calls ask(). If we change model or provider, only this file changes.

The secret key is read from the .env file. It must never be written in code or printed.
"""
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

ROOT = Path(__file__).resolve().parent.parent
MODEL = "openai/gpt-oss-120b"     # check https://console.groq.com/docs/deprecations if it stops working


class MissingKey(SystemExit):
    """In a script this stops the program with a short message. The app catches it and carries on."""


def connect():
    # Copies GROQ_API_KEY from .env into this program. override=True means a key you save
    # while the app is running works straight away, without a restart.
    load_dotenv(ROOT / ".env", override=True)
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise MissingKey("No key found. Open the .env file, add your key after GROQ_API_KEY= and save it.")
    # The free plan allows 10 requests a minute. If we go too fast, the library waits and tries again.
    return Groq(api_key=key, max_retries=5, timeout=60)


def ask(client, rules, question, max_tokens=1500, shape=None):
    """Send the rules and the question. Return the answer text and the number of tokens used.

    shape is optional: a description of the JSON we want back (see extract.py).
    """
    extra = {} if shape is None else {"response_format": {"type": "json_schema", "json_schema": shape}}
    reply = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": rules},       # how the LLM must behave
                  {"role": "user", "content": question}],     # what we want this time
        temperature=0,                     # least random: we want facts, not creativity
        reasoning_effort="low",            # this model "thinks" first; a little is enough here
        max_completion_tokens=max_tokens,  # thinking + answer together
        **extra)
    if reply.choices[0].finish_reason != "stop":
        raise RuntimeError("The answer was cut off. Raise max_tokens.")
    return reply.choices[0].message.content.strip(), reply.usage.total_tokens


def cited_numbers(text):
    """Find the review numbers in an answer: [3], [3][12], [3, 12] and the 【3】 style some models use."""
    groups = re.findall(r"[\[【]([\d,\s]+)[\]】]", text)
    return [int(n) for group in groups for n in re.findall(r"\d+", group)]
