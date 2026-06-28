"""Central configuration for the employee-feedback topic pipeline.

Everything tweakable lives here so the rest of the code stays declarative.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "feedback.xlsx"
OUT_DIR = ROOT / "outputs"

# Column names in the source spreadsheet
COL_ID = "unique_identifier"
COL_TEXT = "employee_feedback"
COL_DEPT = "department"

# ---------------------------------------------------------------- cleaning
# Responses whose alphabetic-only form matches one of these are non-answers.
JUNK_TOKENS = {"na", "nil", "none", "no", "nan", "naa", "wfh", "nilcomment",
               "nocomment", "nocomments", "nilcomments"}
# A response must contain at least this many word tokens to be modelled.
MIN_WORDS = 3

# ---------------------------------------------------------------- embedding
# Any sentence-transformers model works. all-MiniLM-L6-v2 is small (~80MB),
# fast on CPU, and a strong default for short-text semantic clustering.
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ---------------------------------------------------------------- topic layer
# Dimensionality reduction (UMAP) before density clustering (HDBSCAN).
UMAP_N_NEIGHBORS = 12
UMAP_N_COMPONENTS = 5
UMAP_MIN_DIST = 0.0

# HDBSCAN. Small min_cluster_size because the corpus is small (~130 docs).
HDBSCAN_MIN_CLUSTER_SIZE = 5
HDBSCAN_MIN_SAMPLES = 2

# Fallback clustering if HDBSCAN leaves too much as noise.
# If the share of noise (-1) points exceeds this, fall back to KMeans with k
# chosen by silhouette score.
MAX_NOISE_FRACTION = 0.45
KMEANS_K_RANGE = range(4, 11)

# Number of top c-TF-IDF keywords used to label each topic.
TOP_N_KEYWORDS = 8

# ---------------------------------------------------------------- classifier
# A light supervised head trained on (BERT embedding -> discovered topic) so
# new, unseen feedback can be routed to a topic without re-clustering.
CLASSIFIER_TEST_SIZE = 0.25
RANDOM_STATE = 42
