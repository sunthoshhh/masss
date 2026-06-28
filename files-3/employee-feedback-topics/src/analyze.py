"""Objective 2: which topics concern which departments.

Produces a topic x department matrix (counts and within-department share) plus
two figures: a heatmap of the share matrix and a bar chart of sentiment by
department. Everything is written to outputs/.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config as C


def topic_by_department(df: pd.DataFrame, topic_summary: pd.DataFrame):
    """Return (count_table, share_table) indexed by topic label."""
    assigned = df[df["topic"] != -1].copy()
    label_map = dict(zip(topic_summary["topic"], topic_summary["label"]))
    assigned["topic_label"] = assigned["topic"].map(label_map)

    counts = pd.crosstab(assigned["topic_label"], assigned[C.COL_DEPT])
    # Share within each department (column-normalised).
    share = counts.div(counts.sum(axis=0).clip(lower=1), axis=1).round(3)
    return counts, share


def department_summary(df: pd.DataFrame, topic_summary: pd.DataFrame,
                       profiles: pd.DataFrame) -> pd.DataFrame:
    """Per-department rollup that directly answers objective 2.

    For each department reports:
      * n_responses
      * top_topics      — topics with the largest share of that department
      * distinctive     — topics over-represented vs the company-wide average
                          (lift = dept share / overall share); >1 means the
                          department raises this concern more than the company
                          as a whole. This is what separates departments,
                          whereas a shared concern like work-life balance shows
                          up everywhere and is not distinctive.
      * sentiment split — % positive / negative within the department
    """
    assigned = df[df["topic"] != -1].copy()
    label_map = dict(zip(topic_summary["topic"], topic_summary["label"]))
    assigned["topic_label"] = assigned["topic"].map(label_map)

    counts = pd.crosstab(assigned["topic_label"], assigned[C.COL_DEPT])
    share = counts.div(counts.sum(axis=0).clip(lower=1), axis=1)
    overall = counts.sum(axis=1) / counts.sum().sum()        # corpus-wide share

    rows = []
    for dept in counts.columns:
        col = share[dept].sort_values(ascending=False)
        lift = (share[dept] / overall.clip(lower=1e-9)).sort_values(ascending=False)
        lift = lift[col.reindex(lift.index) > 0]             # ignore absent topics
        sent = profiles.loc[profiles[C.COL_DEPT] == dept, "sentiment"]
        sent_pct = sent.value_counts(normalize=True)
        rows.append({
            "department": dept,
            "n_responses": int(counts[dept].sum()),
            "top_topics": "; ".join(
                f"{t} ({col[t]:.0%})" for t in col.head(3).index if col[t] > 0),
            "distinctive_topics": "; ".join(
                f"{t} (x{lift[t]:.1f})" for t in lift.head(2).index),
            "pct_positive": round(100 * sent_pct.get("positive", 0.0), 1),
            "pct_negative": round(100 * sent_pct.get("negative", 0.0), 1),
        })
    return pd.DataFrame(rows)


def plot_heatmap(share: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(share) + 2))
    im = ax.imshow(share.values, aspect="auto", cmap="Blues")
    ax.set_xticks(range(len(share.columns)))
    ax.set_xticklabels(share.columns, rotation=0)
    ax.set_yticks(range(len(share.index)))
    ax.set_yticklabels(share.index, fontsize=8)
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            ax.text(j, i, f"{share.values[i, j]:.0%}",
                    ha="center", va="center", fontsize=8,
                    color="black" if share.values[i, j] < 0.5 else "white")
    ax.set_title("Topic share within each department")
    fig.colorbar(im, ax=ax, shrink=0.7, label="share of dept responses")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sentiment(profiles: pd.DataFrame, path):
    ct = pd.crosstab(profiles[C.COL_DEPT], profiles["sentiment"])
    order = [c for c in ["negative", "neutral", "positive"] if c in ct.columns]
    ct = ct[order]
    ax = ct.plot(kind="bar", stacked=True, figsize=(7, 4),
                 color={"negative": "#d65f5f", "neutral": "#bbbbbb",
                        "positive": "#5fa55f"})
    ax.set_title("Sentiment by department")
    ax.set_ylabel("responses")
    ax.set_xlabel("")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
