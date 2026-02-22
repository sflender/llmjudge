#!/usr/bin/env python3
"""
Download TREC Deep Learning 2019 dataset with real MS MARCO passages.
Uses ir_datasets which handles all downloads automatically.

Relevance scale (TREC DL 2019):
  0 = Irrelevant
  1 = Related (somewhat relevant)
  2 = Highly relevant
  3 = Perfectly relevant
"""

import os
import pandas as pd
import ir_datasets
from tqdm import tqdm

def build_dataset(per_query=15, output_file="data/dataset.csv"):
    """
    Load TREC DL 2019 passage ranking dataset via ir_datasets.
    Samples up to `per_query` qrels from EVERY query so the dataset
    covers all 43 TREC DL 2019 queries, not just the first 1-2.

    Relevance scale:
      0 = Irrelevant
      1 = Related  (topic adjacent but doesn't answer the query)
      2 = Highly relevant
      3 = Perfectly relevant
    """
    from collections import defaultdict
    import random

    os.makedirs("data", exist_ok=True)

    print("Loading msmarco-passage/trec-dl-2019/judged via ir_datasets...")
    print("(First run will download MS MARCO corpus + TREC qrels — this may take a few minutes)\n")

    dataset = ir_datasets.load("msmarco-passage/trec-dl-2019/judged")

    # Build lookup: query_id → query text
    print("Loading queries...")
    queries = {q.query_id: q.text for q in dataset.queries_iter()}
    print(f"  {len(queries)} queries loaded")

    # Collect ALL qrels grouped by query
    print("Grouping qrels by query (loading all 9 k entries)...")
    qrels_by_query = defaultdict(list)
    for qrel in dataset.qrels_iter():
        qrels_by_query[qrel.query_id].append(qrel)
    print(f"  {len(qrels_by_query)} queries with judgments")

    # For each query sample up to per_query qrels, trying to keep
    # at least 1 example of each relevance level present in that query.
    print(f"Sampling up to {per_query} qrels per query across all {len(qrels_by_query)} queries...")
    selected_qrels = []
    for query_id, qrels in qrels_by_query.items():
        by_rel = defaultdict(list)
        for q in qrels:
            by_rel[int(q.relevance)].append(q)
        # round-robin across relevance levels to maximise diversity
        chosen = []
        levels = sorted(by_rel.keys())
        idx = {lvl: 0 for lvl in levels}
        while len(chosen) < per_query:
            added = False
            for lvl in levels:
                if idx[lvl] < len(by_rel[lvl]) and len(chosen) < per_query:
                    chosen.append(by_rel[lvl][idx[lvl]])
                    idx[lvl] += 1
                    added = True
            if not added:
                break
        selected_qrels.extend(chosen)

    random.shuffle(selected_qrels)
    print(f"  {len(selected_qrels)} qrels selected; resolving passage text...")

    # Resolve passage text via the fast on-disk docs store
    print("Loading MS MARCO passage store (large; may take a minute)...")
    docs_store = dataset.docs_store()

    rows = []
    for qrel in tqdm(selected_qrels, desc="Fetching passages"):
        query_text = queries.get(qrel.query_id)
        if query_text is None:
            continue
        try:
            doc = docs_store.get(qrel.doc_id)
        except KeyError:
            continue
        rows.append({
            "query_id":  qrel.query_id,
            "query":     query_text,
            "doc_id":    qrel.doc_id,
            "document":  doc.text,
            "relevance": int(qrel.relevance),
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_file, index=False)

    print(f"\n✓ Saved {len(df)} real query-passage pairs to {output_file}")
    print(f"  Unique queries : {df['query_id'].nunique()}")
    print(f"  Relevance dist : {dict(df['relevance'].value_counts().sort_index())}")
    print(f"\nSample (one per query):")
    print(df.groupby('query_id').first()[["query", "document", "relevance"]].head(4).to_string(max_colwidth=80))
    return df


if __name__ == "__main__":
    build_dataset(per_query=15)
