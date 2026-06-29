"""Load the survey spreadsheet and remove non-answers.

The free-text column is noisy: blanks, "na", "nil", "-", single words, etc.
These carry no topical signal and would pollute the clusters, so we drop them
before embedding. The rule is intentionally explicit and reported, so the
filtering is auditable rather than a silent black box.
"""

from __future__ import annotations
import re
import pandas as pd

import config as C


def _alpha_key(text: str) -> str:
    """Strip everything except letters, lowercased — for junk matching."""
    return re.sub(r"[^a-z]", "", str(text).strip().lower())


def is_junk(text: str) -> bool:
    """True if a response is a non-answer or too short to model."""
    raw = str(text).strip()
    if _alpha_key(raw) in C.JUNK_TOKENS:
        return True
    words = re.findall(r"[A-Za-z]{2,}", raw)
    return len(words) < C.MIN_WORDS


def load_clean() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean_df, dropped_df).

    clean_df has the same columns as the source plus nothing extra; it is the
    set of rows that will be embedded and clustered.
    """
    df = pd.read_excel(C.DATA_FILE, dtype={C.COL_ID: str})
    df[C.COL_TEXT] = df[C.COL_TEXT].astype(str).str.strip()

    junk_mask = df[C.COL_TEXT].apply(is_junk)
    clean = df.loc[~junk_mask].reset_index(drop=True)
    dropped = df.loc[junk_mask].reset_index(drop=True)
    return clean, dropped


if __name__ == "__main__":
    clean, dropped = load_clean()
    print(f"Loaded {len(clean) + len(dropped)} rows")
    print(f"  kept   : {len(clean)}")
    print(f"  dropped: {len(dropped)}")
    print("\nKept per department:")
    print(clean[C.COL_DEPT].value_counts().to_string())
