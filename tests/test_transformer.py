"""Checks on the comparison code. A stand-in replaces the real transformer, so no model is needed."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from compare_transformer import f1_gap_interval, negative_chance
from load_reviews import natural_text


def test_natural_text_handles_missing_titles():
    reviews = pd.DataFrame({"title": ["Nice", ""], "review": ["Fits well!", "Too BIG."]})
    assert natural_text(reviews).tolist() == ["Nice. Fits well!", "Too BIG."]


def test_negative_chance_picks_the_right_label():
    def stand_in(texts, **settings):      # returns the labels in a different order each time
        return [[{"label": "POSITIVE", "score": 0.9}, {"label": "NEGATIVE", "score": 0.1}],
                [{"label": "NEGATIVE", "score": 0.8}, {"label": "POSITIVE", "score": 0.2}]]
    assert negative_chance(stand_in, ["a", "b"]).tolist() == [0.1, 0.8]


def test_gap_is_negative_when_our_model_is_better():
    y = [1, 0] * 50
    low, high = f1_gap_interval(y, p_ours=y, p_theirs=[1 - v for v in y], rounds=50)
    assert low < 0 and high < 0
