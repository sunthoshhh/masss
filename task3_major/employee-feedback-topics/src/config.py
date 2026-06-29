"""Central configuration for the employee-feedback topic pipeline.

Everything tweakable lives here so the rest of the code stays declarative.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "feedback.xlsx"
OUT_DIR = ROOT / "outputs"

COL_ID = "unique_identifier"
COL_TEXT = "employee_feedback"
COL_DEPT = "department"

JUNK_TOKENS = {"na", "nil", "none", "no", "nan", "naa", "wfh", "nilcomment",
               "nocomment", "nocomments", "nilcomments"}
MIN_WORDS = 3

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

UMAP_N_NEIGHBORS = 12
UMAP_N_COMPONENTS = 5
UMAP_MIN_DIST = 0.0

HDBSCAN_MIN_CLUSTER_SIZE = 5
HDBSCAN_MIN_SAMPLES = 2

MAX_NOISE_FRACTION = 0.45
KMEANS_K_RANGE = range(4, 11)

TOP_N_KEYWORDS = 8

CLASSIFIER_TEST_SIZE = 0.25
RANDOM_STATE = 42
