"""End-to-end pipeline for Statement 2 (employee survey free-text analysis).

Run from the src/ directory:

    cd src && python main.py

Stages:
    1. load + clean            (data_prep)
    2. BERT sentence embeddings (embed)            <- "use BERT to encode"
    3. topic discovery          (topics)           <- "layer on top": cluster
    4. linear classification head (classifier)     <- "layer on top": classify
    5. topic x department       (analyze)          <- objective 2
    6. individual profiles      (profiles)         <- objective 3 (bonus)

All artefacts land in ../outputs/.
"""
import json
import numpy as np

import config as C
import data_prep
import embed
import topics
import classifier
import analyze
import profiles


def main():
    C.OUT_DIR.mkdir(exist_ok=True)

    # 1. ----------------------------------------------------- clean
    clean, dropped = data_prep.load_clean()
    print(f"[1] cleaned: kept {len(clean)} / dropped {len(dropped)}")

    # 2. ----------------------------------------------------- embed (BERT)
    print("[2] embedding with BERT ...")
    emb = embed.embed(clean[C.COL_TEXT].tolist())

    # 3. ----------------------------------------------------- topics
    clean, topic_summary, method = topics.discover_topics(clean, emb)
    n_topics = len(topic_summary)
    print(f"[3] discovered {n_topics} topics via {method}")
    topic_summary.to_csv(C.OUT_DIR / "topics.csv", index=False)

    # 4. ----------------------------------------------------- classifier head
    print("[4] training linear classification head ...")
    _, report, _ = classifier.train_head(emb, clean["topic"].to_numpy())
    (C.OUT_DIR / "classifier_report.txt").write_text(report)

    # 5. ----------------------------------------------------- topic x dept
    counts, share = analyze.topic_by_department(clean, topic_summary)
    counts.to_csv(C.OUT_DIR / "topic_by_department_counts.csv")
    share.to_csv(C.OUT_DIR / "topic_by_department_share.csv")
    analyze.plot_heatmap(share, C.OUT_DIR / "topic_by_department.png")

    # 6. ----------------------------------------------------- profiles (bonus)
    prof = profiles.build_profiles(clean, topic_summary)
    prof.to_csv(C.OUT_DIR / "individual_profiles.csv", index=False)
    analyze.plot_sentiment(prof, C.OUT_DIR / "sentiment_by_department.png")

    # per-department rollup (readable answer to objective 2)
    dept_summary = analyze.department_summary(clean, topic_summary, prof)
    dept_summary.to_csv(C.OUT_DIR / "department_summary.csv", index=False)

    # per-document topic assignment (audit trail)
    clean[[C.COL_ID, C.COL_DEPT, C.COL_TEXT, "topic"]].to_csv(
        C.OUT_DIR / "document_topics.csv", index=False)

    # run summary
    summary = {
        "rows_total": int(len(clean) + len(dropped)),
        "rows_kept": int(len(clean)),
        "rows_dropped": int(len(dropped)),
        "n_topics": int(n_topics),
        "clustering_method": method,
        "topics": topic_summary[["topic", "label", "size"]].to_dict("records"),
    }
    (C.OUT_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== TOPICS ===")
    for _, r in topic_summary.iterrows():
        print(f"  [{r['size']:>3}] {r['label']}")
    print("\n=== BY DEPARTMENT ===")
    for _, r in dept_summary.iterrows():
        print(f"  {r['department']} (n={r['n_responses']}, "
              f"{r['pct_negative']:.0f}% neg): top = {r['top_topics']}")
        print(f"      distinctive: {r['distinctive_topics']}")
    print("\n=== CLASSIFIER (held-out) ===")
    print(report)
    print(f"\nAll outputs written to {C.OUT_DIR}")


if __name__ == "__main__":
    main()
