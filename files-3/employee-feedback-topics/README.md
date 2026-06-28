# Employee Survey Free-Text Analysis (Statement 2)

Discover the topics in open-ended employee survey responses, see how those
topics differ across departments, and infer a lightweight profile per
respondent.

## Approach

The design follows a simple, well-understood recipe: **use a BERT encoder to
turn each response into a sentence embedding, then put lightweight layers on
top of those embeddings to classify and solve each objective.**

```
                          ┌─────────────────────── layers on top ──────────────────────┐
 text ──► clean ──► BERT embeddings ──► UMAP ──► HDBSCAN ──► c-TF-IDF ──► TOPICS
                          │                  (cluster)      (label)        │
                          │                                                ├─► topic × department  (obj. 2)
                          └──► linear classification head ──► route new text to a topic
                                                                           └─► per-individual profiles (obj. 3)
```

1. **Encode (BERT).** `sentence-transformers/all-MiniLM-L6-v2`, a BERT encoder
   with a pooling layer, maps each response to a 384-d vector where cosine
   distance reflects meaning. (`src/embed.py`)
2. **Topic layer (unsupervised).** UMAP reduces the vectors; HDBSCAN finds
   density-based clusters (with a KMeans fallback for small/noisy corpora);
   class-based TF-IDF labels each cluster with its most distinctive words.
   This is a transparent, from-components BERTopic. (`src/topics.py`)
3. **Classification layer (supervised).** A single `torch.nn.Linear` head is
   trained on `(embedding → discovered topic)` so any *new* response can be
   routed to a topic in one forward pass without re-clustering. The BERT
   encoder stays frozen, so it trains in seconds on CPU. (`src/classifier.py`)
4. **Profiles (bonus).** From each response we infer sentiment (VADER),
   engagement (length), stance (constructive vs expressive), and the concern
   raised. (`src/profiles.py`)

## What it answers

| Objective | Where |
|---|---|
| (1) Set of topics in the responses | `outputs/topics.csv`, `run_summary.json` |
| (2) Topics concerning each department | `outputs/topic_by_department_{counts,share}.csv`, `topic_by_department.png` |
| (3) Profile of individuals (bonus) | `outputs/individual_profiles.csv`, `sentiment_by_department.png` |

## How the two id columns are used

The source has three columns: individual id, department id, response text. The
analysis is divided along both id axes:

- **By department (objective 2).** `department_summary.csv` is the readable
  answer: for each department it lists its *dominant* topics (largest share of
  that department's responses) and its *distinctive* topics — those
  over-represented versus the company-wide average (`lift = dept share /
  overall share`; lift > 1 means raised more here than across the company).
  Distinctiveness is what separates departments: a concern such as work-life
  balance appears everywhere and is therefore *not* distinctive, while a
  high-lift topic is specific to that department. The full
  `topic_by_department` matrix and heatmap back this up.
- **By individual (objective 3).** Each `unique_identifier` is unique in the
  file, so there is exactly one response per person; `individual_profiles.csv`
  is keyed on `unique_identifier` and carries that person's department,
  inferred sentiment, engagement, stance, and the concern (topic) they raised.

A note on what is *not* done: we do not train a classifier to predict
department from text. Department is far more useful as a **grouping** variable
for the topics than as a prediction target — the main concerns cut across
departments, so a text→department classifier would be both weak and
uninformative, whereas the topic × department cross-tab is exactly the insight
the objective asks for.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

First run downloads the MiniLM weights (~80 MB) from Hugging Face
automatically; an internet connection is needed once.

## Run

```bash
cd src
python main.py
```

Artefacts are written to `outputs/`:

| File | Contents |
|---|---|
| `topics.csv` | topic id, label, size, top keywords |
| `document_topics.csv` | every response with its assigned topic (audit trail) |
| `topic_by_department_share.csv` | topic × department, normalised within department |
| `topic_by_department.png` | heatmap of the above |
| `department_summary.csv` | per-department dominant + **distinctive** topics, sentiment split |
| `individual_profiles.csv` | sentiment / engagement / stance / concern per id |
| `sentiment_by_department.png` | stacked sentiment bars per department |
| `classifier_report.txt` | held-out precision/recall of the routing head |
| `run_summary.json` | one-glance summary of the whole run |

You can run any stage standalone, e.g. `python data_prep.py` to inspect the
cleaning, since each module has its own `__main__`.

## Data cleaning

The free-text column contains non-answers ("na", "nil", "-", blanks, single
words). `data_prep.py` removes responses whose alphabetic form is a known
non-answer or that have fewer than `MIN_WORDS` (default 3) word tokens. On the
provided file this keeps 132 of 155 responses. The rule is explicit and the
dropped rows are reported, so the filtering is auditable. Adjust `MIN_WORDS`
and `JUNK_TOKENS` in `config.py`.

## Tuning

All knobs live in `src/config.py`: the embedding model, UMAP/HDBSCAN
parameters, the noise threshold that triggers the KMeans fallback, the number
of keywords per topic, and the classifier split. Defaults are tuned for a
small (~130-response) corpus.

## Limitations & notes

- The corpus is small, so topic granularity is sensitive to cluster
  parameters; HDBSCAN labels genuine outliers as topic `-1` rather than forcing
  them into a cluster. Increase `MIN_CLUSTER_SIZE` for fewer, broader topics.
- Profiles are inferences from a single short text and are labelled as such —
  they are attitudinal/behavioural cues, not assertions about the person.
- VADER is a lexicon sentiment model; for production, swap in a transformer
  sentiment classifier (one extra Hugging Face pipeline).
- For a batteries-included alternative, the same pipeline can be expressed in
  ~10 lines with the `bertopic` library; it is built explicitly here so each
  stage is visible and tunable.
