# Employee Survey Free-Text Analysis (Statement 2)

Discover the topics in open-ended employee survey responses, see how those
topics differ across departments, and infer a lightweight profile per
respondent.

## Approach

The recipe: **use a BERT encoder to turn each response into a sentence
embedding, then put lightweight layers on top of those embeddings to classify
and solve each objective.**

```
                          ┌─────────────────────── layers on top ──────────────────────┐
 text ──► clean ──► BERT embeddings ──► UMAP ──► HDBSCAN ──► c-TF-IDF ──► TOPICS
                          │                  (cluster)      (label)        │
                          │                                                ├─► topic × department  (obj. 2)
                          └──► linear classification head ──► route new text to a topic
                                                                           └─► per-individual profiles (obj. 3)
```

1. **Encode (BERT).** `all-MiniLM-L6-v2` maps each response to a 384-d vector
   where cosine distance reflects meaning.
2. **Topic layer (unsupervised).** UMAP reduces the vectors; the reduced
   points are clustered into topics; class-based TF-IDF labels each cluster
   with its most distinctive words. A transparent, from-components BERTopic.
   Clustering uses **HDBSCAN if it is installed, otherwise KMeans** (k chosen by
   silhouette score) — the code runs fully either way, and KMeans is the
   default since `hdbscan` is an optional, compiler-dependent extra.
3. **Classification layer (supervised).** A single linear layer learns
   `embedding → discovered topic`, so any new response can be routed to a topic
   in one pass. The BERT encoder is frozen, so it trains in seconds on CPU.
4. **Profiles (bonus).** Per response: sentiment (VADER), engagement (length),
   stance (constructive vs expressive), and the concern raised.

## Project structure

```
employee-feedback-topics/
├── data/
│   └── feedback.xlsx
├── outputs/
├── requirements.txt
├── README.md
└── src/
    ├── config.py
    ├── data_prep.py
    ├── embed.py
    ├── topics.py
    ├── classifier.py
    ├── analyze.py
    ├── profiles.py
    └── main.py
```

## What each file does

- **`config.py`** — every tunable setting in one place: file paths, cleaning
  rules, model name, UMAP/clustering params, keyword count, classifier split.
  Change behaviour here, not in the logic files.
- **`data_prep.py`** — loads the spreadsheet and drops non-answers ("na",
  "nil", "-", blanks, one-word replies). Keeps 132 of 155 rows and reports what
  it dropped.
- **`embed.py`** — loads the BERT model and turns each response into a
  384-number embedding. The only step that downloads anything (the model, once).
- **`topics.py`** — the core. Reduces the embeddings (UMAP), clusters them into
  topics (HDBSCAN or KMeans), and names each topic with c-TF-IDF keywords.
  Answers objective 1.
- **`classifier.py`** — trains the small linear head that maps an embedding to
  its topic, so new text can be classified without re-clustering everything.
- **`analyze.py`** — builds the topic × department crosstab, the per-department
  summary (dominant + distinctive topics), and the plots. Answers objective 2.
- **`profiles.py`** — builds the per-person profile: sentiment, engagement,
  stance, concern. Answers objective 3.
- **`main.py`** — runs the whole pipeline in order and writes every output
  file. This is the file you run.

## What it answers

| Objective | Where |
|---|---|
| (1) Set of topics in the responses | `outputs/topics.csv`, `run_summary.json` |
| (2) Topics concerning each department | `outputs/department_summary.csv`, `topic_by_department*.csv`, `topic_by_department.png` |
| (3) Profile of individuals (bonus) | `outputs/individual_profiles.csv`, `sentiment_by_department.png` |

## How the two id columns are used

- **By department (objective 2).** `department_summary.csv` lists each
  department's *dominant* topics (largest share of its responses) and its
  *distinctive* topics — those over-represented versus the company average
  (`lift = dept share / overall share`). A concern like work-life balance shows
  up everywhere so isn't distinctive; a high-lift topic is specific to that
  department.
- **By individual (objective 3).** Each `unique_identifier` appears once, so
  there's one profile per person — their department, sentiment, engagement,
  stance, and the concern (topic) they raised.

We deliberately do *not* train a classifier to predict department from text:
the main concerns cut across departments, so the topic × department cross-tab
is the more informative answer.

## Requirements

- **Python** 3.9–3.12 recommended.
- **Disk space:** ~3–4 GB free. Most of this is PyTorch; `requirements.txt`
  installs the CPU-only build (~600 MB download) rather than the multi-GB CUDA
  build, but pip needs roughly double that free during unpacking. The BERT
  model adds ~90 MB (cached to your home folder, downloaded once).
- **Memory (RAM):** ~2 GB is comfortable. The corpus is small (~130 short
  responses); embedding and clustering peak well under 2 GB. No GPU needed —
  everything runs on CPU.
- **`hdbscan` is optional.** It compiles from C++ and needs a build toolchain
  (e.g. MS C++ Build Tools on Windows). If it isn't installed, the pipeline
  clusters with KMeans instead — no compiler required, and `requirements.txt`
  skips it by default. To use it anyway: `conda install -c conda-forge hdbscan`
  (no compiler) or `pip install hdbscan` (needs one).

## Setup

Create and activate a virtual environment, then install dependencies.

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Windows (Command Prompt)**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

When the environment is active your prompt shows `(.venv)`. In VS Code, also
select it via Command Palette → "Python: Select Interpreter" → the `.venv`
entry, so the Run button uses it.

First run downloads the MiniLM weights (~90 MB) from Hugging Face once.

## Run

```bash
cd src
python main.py
```

## Outputs

| File | Contents |
|---|---|
| `topics.csv` | topic id, label, size, top keywords |
| `document_topics.csv` | every response with its assigned topic (audit trail) |
| `topic_by_department_share.csv` | topic × department, normalised within department |
| `topic_by_department.png` | heatmap of the above |
| `department_summary.csv` | per-department dominant + distinctive topics, sentiment split |
| `individual_profiles.csv` | sentiment / engagement / stance / concern per id |
| `sentiment_by_department.png` | stacked sentiment bars per department |
| `classifier_report.txt` | held-out precision/recall of the routing head |
| `run_summary.json` | one-glance summary of the whole run |

Each module also runs standalone (e.g. `python data_prep.py`) to inspect that
stage on its own.

## Data cleaning

`data_prep.py` removes responses whose alphabetic form is a known non-answer or
that have fewer than `MIN_WORDS` (default 3) words — 132 of 155 kept, with the
dropped rows reported so the filter is auditable. Adjust `MIN_WORDS` and
`JUNK_TOKENS` in `config.py`.
