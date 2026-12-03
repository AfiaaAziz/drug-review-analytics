"""
live_scorer.py
--------------
Scores ONE review in plain Python (no Spark), for the dashboard's live
analyzer. It repeats exactly what the Spark pipeline does:

    lower-case text -> tokens [a-z']+ (length >= 2) -> remove stop words
    -> unigrams + bigrams -> term counts -> x IDF -> linear model

The weights come from Spark models trained in 06_export_live_model.py,
which also checks that this scorer and Spark give the same numbers.

Files (written by step 06):
    outputs/live_model_weights.csv   term, sentiment_weight, rating_weight
                                     (weight = model coefficient x IDF of the term)
    outputs/live_model_meta.json     intercepts, stop words, tokenizer settings,
                                     the "mixed / neutral" probability band
"""

import csv
import html
import json
import math
import re
from collections import Counter
from pathlib import Path

LABEL_POSITIVE = "Positive"
LABEL_NEGATIVE = "Negative"
LABEL_MIXED = "Mixed / neutral"


class LiveModel:
    def __init__(self, weights_csv, meta_json):
        meta = json.loads(Path(meta_json).read_text(encoding="utf-8"))
        self.meta = meta
        self.token_re = re.compile(meta["token_pattern"])
        self.min_len = int(meta["min_token_length"])
        self.stop = set(meta["stop_words"])
        self.use_bigrams = bool(meta["use_bigrams"])
        self.b_sent = float(meta["sentiment_intercept"])
        self.b_rate = float(meta["rating_intercept"])
        self.band_low, self.band_high = meta["mixed_band"]
        self.w_sent, self.w_rate = {}, {}
        with open(weights_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ws, wr = float(row["sentiment_weight"]), float(row["rating_weight"])
                if ws:
                    self.w_sent[row["term"]] = ws
                if wr:
                    self.w_rate[row["term"]] = wr

    @staticmethod
    def clean(text):
        """Same cleaning as step 01: HTML entities, extra spaces, lower case."""
        return re.sub(r"\s+", " ", html.unescape(text or "")).strip().lower()

    def terms(self, text, already_clean=False):
        text = (text or "").lower() if already_clean else self.clean(text)
        tokens = [t for t in self.token_re.findall(text) if len(t) >= self.min_len]
        words = [t for t in tokens if t not in self.stop]
        if self.use_bigrams:
            return words + [f"{a} {b}" for a, b in zip(words, words[1:])]
        return words

    def predict(self, text, already_clean=False):
        """already_clean=True for text that went through step 01 (review_clean)."""
        counts = Counter(self.terms(text, already_clean))
        contrib = {t: c * self.w_sent[t] for t, c in counts.items() if t in self.w_sent}
        margin = self.b_sent + sum(contrib.values())
        p_pos = 1 / (1 + math.exp(-margin)) if margin > -500 else 0.0
        rating_raw = self.b_rate + sum(c * self.w_rate.get(t, 0.0) for t, c in counts.items())
        if p_pos > self.band_high:
            label = LABEL_POSITIVE
        elif p_pos < self.band_low:
            label = LABEL_NEGATIVE
        else:
            label = LABEL_MIXED
        return {
            "label": label,
            "p_positive": p_pos,
            "rating": min(10.0, max(1.0, rating_raw)),
            "rating_raw": rating_raw,
            "known_terms": len(contrib),
            # words that pushed the prediction most, (term, contribution to the log-odds)
            "contributions": sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True),
        }
