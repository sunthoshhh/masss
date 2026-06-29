"""Bonus (objective 3): infer a lightweight profile per individual.

Each individual leaves one free-text response, so we infer what we reasonably
can from that single signal — not demographics, but behavioural/attitudinal
cues that are defensible from text alone:

  * sentiment      — VADER compound score -> positive / neutral / negative
  * engagement     — response length (word count); longer answers signal more
                     invested respondents
  * stance         — constructive (offers suggestions) vs venting, detected
                     from modal/suggestion cues ("should", "could", "wish",
                     "suggest", "recommend", "need to", "more")
  * concern        — the topic their response was assigned to

We are deliberately conservative: these are inferences from one short text and
are labelled as such, not asserted as ground truth about the person.
"""

from __future__ import annotations
import re
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import config as C

_SUGGESTION_CUES = re.compile(
    r"\b(should|could|would|wish|suggest|recommend|need to|ought|"
    r"more|better|improve|propose|hope)\b", re.I
)


def _sentiment_label(compound: float) -> str:
    if compound >= 0.25:
        return "positive"
    if compound <= -0.25:
        return "negative"
    return "neutral"


def build_profiles(df: pd.DataFrame, topic_summary: pd.DataFrame) -> pd.DataFrame:
    sia = SentimentIntensityAnalyzer()
    label_map = dict(zip(topic_summary["topic"], topic_summary["label"]))

    rows = []
    for _, r in df.iterrows():
        text = str(r[C.COL_TEXT])
        compound = sia.polarity_scores(text)["compound"]
        words = len(re.findall(r"[A-Za-z]+", text))
        rows.append({
            C.COL_ID: r[C.COL_ID],
            C.COL_DEPT: r[C.COL_DEPT],
            "sentiment": _sentiment_label(compound),
            "sentiment_score": round(compound, 3),
            "engagement": "high" if words >= 40 else "medium" if words >= 15 else "low",
            "word_count": words,
            "stance": "constructive" if _SUGGESTION_CUES.search(text) else "expressive",
            "concern_topic": label_map.get(r["topic"], "unassigned / outlier"),
        })
    return pd.DataFrame(rows)
