"""The 'layer on top' that turns embeddings into interpretable topics.

Pipeline (this is the core of a BERTopic-style approach, built explicitly so
each stage is visible and tunable):

    embeddings ->  UMAP (reduce)  ->  HDBSCAN (cluster)  ->  c-TF-IDF (label)

1. UMAP compresses the 384-d BERT vectors to a few dimensions where density
   clustering behaves well.
2. HDBSCAN finds clusters of varying density and marks outliers as noise
   (label -1). On a small corpus this can over-flag noise, so we fall back to
   KMeans (k chosen by silhouette) when that happens.
3. c-TF-IDF (class-based TF-IDF) treats all documents in a cluster as one
   pseudo-document and surfaces the words that are distinctive to that cluster
   — these become the human-readable topic label.
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import umap
import hdbscan

import config as C


# ------------------------------------------------------------------ reduce
def reduce_dims(embeddings: np.ndarray) -> np.ndarray:
    reducer = umap.UMAP(
        n_neighbors=C.UMAP_N_NEIGHBORS,
        n_components=C.UMAP_N_COMPONENTS,
        min_dist=C.UMAP_MIN_DIST,
        metric="cosine",
        random_state=C.RANDOM_STATE,
    )
    return reducer.fit_transform(embeddings)


# ------------------------------------------------------------------ cluster
def cluster(reduced: np.ndarray) -> tuple[np.ndarray, str]:
    """Return (labels, method_used)."""
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=C.HDBSCAN_MIN_CLUSTER_SIZE,
        min_samples=C.HDBSCAN_MIN_SAMPLES,
        metric="euclidean",
        cluster_selection_method="eom",
    )
    labels = clusterer.fit_predict(reduced)

    noise_frac = np.mean(labels == -1)
    if noise_frac <= C.MAX_NOISE_FRACTION and len(set(labels) - {-1}) >= 2:
        return labels, f"HDBSCAN (noise={noise_frac:.0%})"

    # Fallback: KMeans with k chosen by silhouette.
    best_k, best_score, best_labels = None, -1.0, None
    for k in C.KMEANS_K_RANGE:
        if k >= len(reduced):
            break
        km = KMeans(n_clusters=k, random_state=C.RANDOM_STATE, n_init=10)
        lab = km.fit_predict(reduced)
        score = silhouette_score(reduced, lab)
        if score > best_score:
            best_k, best_score, best_labels = k, score, lab
    return best_labels, f"KMeans (k={best_k}, silhouette={best_score:.2f})"


# ------------------------------------------------------------------ c-TF-IDF
def _ctfidf(docs: list[str], labels: np.ndarray) -> dict[int, list[str]]:
    """Top distinctive keywords per cluster via class-based TF-IDF."""
    vec = CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)
    counts = vec.fit_transform(docs)               # (n_docs, n_terms)
    vocab = np.array(vec.get_feature_names_out())

    topic_ids = sorted(set(labels) - {-1})
    # Sum term counts per cluster -> (n_topics, n_terms)
    per_topic = np.vstack([
        np.asarray(counts[labels == t].sum(axis=0)).ravel() for t in topic_ids
    ])

    # Standard class-based TF-IDF (BERTopic formulation):
    #   tf  = term freq within a class, normalised by class length
    #   idf = log(1 + A / f_t),  A = avg words per class, f_t = term freq
    #         summed across all classes -> down-weights words common to every
    #         cluster (e.g. "company", "work") and surfaces distinctive ones.
    tf = per_topic / per_topic.sum(axis=1, keepdims=True).clip(min=1)
    f_t = per_topic.sum(axis=0).clip(min=1e-9)          # (n_terms,)
    A = per_topic.sum() / max(len(topic_ids), 1)        # scalar
    idf = np.log(1 + A / f_t)                           # (n_terms,)
    ctfidf = tf * idf                                   # (n_topics, n_terms)

    keywords = {}
    for i, t in enumerate(topic_ids):
        top = np.argsort(ctfidf[i])[::-1][: C.TOP_N_KEYWORDS]
        keywords[t] = vocab[top].tolist()
    return keywords


# ------------------------------------------------------------------ orchestrate
def discover_topics(df: pd.DataFrame, embeddings: np.ndarray):
    """Attach a 'topic' column to df and return (df, summary, method)."""
    reduced = reduce_dims(embeddings)
    labels, method = cluster(reduced)
    df = df.copy()
    df["topic"] = labels

    keywords = _ctfidf(df[C.COL_TEXT].tolist(), labels)

    rows = []
    for t in sorted(set(labels) - {-1}):
        kw = keywords.get(t, [])
        rows.append({
            "topic": t,
            "label": ", ".join(kw[:4]),
            "size": int((labels == t).sum()),
            "keywords": ", ".join(kw),
        })
    summary = pd.DataFrame(rows).sort_values("size", ascending=False)
    summary["label"] = "Topic " + summary["topic"].astype(str) + ": " + summary["label"]
    return df, summary, method
