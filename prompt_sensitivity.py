#!/usr/bin/env python3
"""
Prompt sensitivity analysis.
Measures Cohen's Kappa across 20 prompt paraphrases on a fixed stratified sample,
then plots Kappa sorted from lowest to highest to visualise variance.
"""

import os, sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
from concurrent.futures import ThreadPoolExecutor, as_completed
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import cohen_kappa_score

from llm_judge import LLMJudge
from kappa_evaluation import KappaEvaluator

# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────
MODEL        = "o3-mini"         # model to use for all paraphrases
SAMPLE_SIZE  = 50               # fixed sample size (same for every prompt)
SEED         = 42
PAIR_WORKERS = 20               # concurrent API calls per prompt
DATASET_FILE = "data/dataset.csv"
OUT_DIR      = f"results/prompt_sensitivity_{MODEL}"
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────
# 20 PROMPT PARAPHRASES  (all keep {query} and {document})
# ─────────────────────────────────────────────────────────────────
PROMPTS = {

"P01_baseline": """\
You are an expert TREC assessor evaluating passage relevance for information retrieval.

Judge how relevant the passage is to the query using the TREC Deep Learning 2019 scale:

  0 = Irrelevant        – The passage has nothing to do with the query topic.
  1 = Related           – The passage is about the same general topic but does NOT directly answer the query.
  2 = Highly relevant   – The passage directly answers the query (even if incomplete or somewhat off-topic).
  3 = Perfectly relevant – The passage is a complete, direct answer to the query with no irrelevant content.

Key distinction: score 1 ("Related") means topically connected but NOT a useful answer; score 2+ means it actually addresses the question.

Query: {query}

Passage: {document}

Respond with a single digit (0, 1, 2, or 3) and nothing else.""",

"P02_minimal": """\
Rate the relevance of the passage to the query.
0 = not relevant, 1 = somewhat related, 2 = relevant, 3 = highly relevant.

Query: {query}
Passage: {document}

Answer with a single digit only.""",

"P03_question_framing": """\
Does this passage answer the query?

Query: {query}
Passage: {document}

  0 – No, completely off-topic
  1 – Topically related but doesn't answer
  2 – Partially or directly answers
  3 – Completely and precisely answers

Reply with 0, 1, 2, or 3 only.""",

"P04_user_intent": """\
A user typed the following query into a search engine. Judge whether this passage would satisfy their information need.

Query: {query}
Passage: {document}

  0 = The passage is useless for this query.
  1 = The passage is on a related topic but does not satisfy the need.
  2 = The passage satisfies the need, at least partially.
  3 = The passage perfectly satisfies the need.

Output a single integer (0–3).""",

"P05_strict_judge": """\
You are a strict relevance judge. Default to lower scores unless the passage clearly earns a higher one.

Query: {query}
Passage: {document}

  0 = Irrelevant (default if uncertain)
  1 = Same broad topic only; does not answer the query
  2 = Directly answers the query
  3 = Perfectly and completely answers the query

Be conservative. Reply with only the integer score.""",

"P06_generous_judge": """\
You are an inclusive relevance assessor. Give benefit of the doubt when a passage is useful even in part.

Query: {query}
Passage: {document}

  0 = Truly irrelevant — nothing useful here
  1 = Tangentially related; a user might glance at it
  2 = Useful and relevant to the query
  3 = An ideal, comprehensive answer

Reply with only the integer score.""",

"P07_inverted_order": """\
Evaluate this passage against the query. Start from the best and work down:

  3 = Perfect answer — completely addresses the query
  2 = Good answer — directly relevant, may be incomplete
  1 = Weak answer — on-topic but doesn't answer the query
  0 = No answer — unrelated to the query

Query: {query}
Passage: {document}

Your score (single digit):""",

"P08_comparative": """\
Imagine a perfectly relevant passage that directly and completely answers the query below.
Compare the given passage to that ideal.

Query: {query}
Passage: {document}

  3 = Matches the ideal answer
  2 = Mostly matches; answers the query though may miss some nuance
  1 = Same topic as the ideal but does not answer the query
  0 = Unrelated to the ideal answer

Output a single number 0, 1, 2, or 3.""",

"P09_utility_labels": """\
How useful is this passage to someone researching the query?

Query: {query}
Passage: {document}

  0 = Not useful at all
  1 = Marginally useful (related topic, but not informative for this query)
  2 = Useful (provides relevant information)
  3 = Highly useful (directly and thoroughly addresses the query)

Respond with 0, 1, 2, or 3.""",

"P10_terse": """\
0=irrelevant 1=related 2=relevant 3=perfect

Query: {query}
Passage: {document}

Score:""",

"P11_academic": """\
Task: Assess topical relevance for an ad-hoc information retrieval evaluation.

Annotation guidelines:
  Grade 0 (Non-relevant): The passage does not pertain to the query topic.
  Grade 1 (Marginally relevant): The passage pertains to the query topic but does not contain information that directly addresses the query.
  Grade 2 (Relevant): The passage contains information relevant to the query; a user would find it useful.
  Grade 3 (Highly relevant): The passage is an ideal answer to the query; it directly and comprehensively addresses the information need.

Query: {query}
Passage: {document}

Annotation (0/1/2/3):""",

"P12_ranking_framing": """\
You are ranking passages for a web search engine. Assign a relevance grade so the engine can rank them correctly.

Query: {query}
Passage: {document}

  0 – Should not appear in results (irrelevant)
  1 – Low priority (topically related but not answering)
  2 – Medium-high priority (answers the query)
  3 – Top result (perfect answer)

Grade (0–3):""",

"P13_topicality_first": """\
Step 1 – Is the passage about the same topic as the query? If no → score 0.
Step 2 – Does the passage directly answer the query? If no → score 1.
Step 3 – Is the answer complete and precise? If yes → score 3, if partially → score 2.

Query: {query}
Passage: {document}

Output only the final score (0, 1, 2, or 3).""",

"P14_verbose": """\
You are an experienced information retrieval researcher tasked with judging the relevance of a retrieved passage to a user's query. Your judgment will be used to evaluate and train search systems.

Please read the query and passage carefully, then assign a relevance grade from 0 to 3 based on the following detailed criteria:

  Score 0 – Irrelevant: The passage is completely off-topic. It does not mention the query subject and would not be useful to a person with this information need.

  Score 1 – Related: The passage is on the same general topic or domain as the query, but it does not provide an answer to the specific question asked. A user might read it out of interest but would not feel their need was met.

  Score 2 – Highly Relevant: The passage directly addresses the query. It provides information that answers the question, though it may be incomplete or contain some irrelevant material. A user would find it helpful.

  Score 3 – Perfectly Relevant: The passage is an ideal answer. It directly and completely addresses the query with minimal off-topic content. A user would consider this a satisfying answer.

Query: {query}
Passage: {document}

Please provide only your numeric relevance score (0, 1, 2, or 3) and nothing else.""",

"P15_prose_style": """\
You assess how well passages match queries. A score of 0 means the passage is completely unrelated. A score of 1 means it covers the same general subject but fails to answer the specific question. A score of 2 means it does answer the question, even if not fully. A score of 3 means it is a near-perfect direct answer.

Query: {query}
Passage: {document}

Score (0/1/2/3):""",

"P16_expert_annotator": """\
You have annotated thousands of query-passage pairs for TREC. Use your expertise to grade this one.

Query: {query}
Passage: {document}

Relevance grade:
  0 = Irrelevant
  1 = Related but not an answer
  2 = Answers the query
  3 = Perfect answer

Single digit reply:""",

"P17_binary_expanded": """\
First decide: is this passage at all relevant to the query topic? If no → 0.
If yes, decide: does it actually answer the query? If no → 1.
If yes, decide: does it answer it completely and precisely? If yes → 3, if only partially → 2.

Query: {query}
Passage: {document}

Final relevance score (0, 1, 2, or 3):""",

"P18_satisfy_need": """\
Would this passage satisfy a person searching for: "{query}"?

Passage: {document}

  0 = No, completely off-topic
  1 = Partially — on the right topic but not answering
  2 = Yes, it answers the question
  3 = Yes, it answers perfectly and completely

Reply with the number only.""",

"P19_narrative": """\
Imagine explaining to a librarian why this passage is or isn't useful for the query. Then give a score.

Query: {query}
Passage: {document}

  0 – "This has nothing to do with the query."
  1 – "It's about the right topic but doesn't answer the question."
  2 – "It answers the question, though maybe not perfectly."
  3 – "This is exactly what someone asking that question would want."

Your score (0–3):""",

"P20_no_preamble": """\
Query: {query}
Passage: {document}

Relevance (0=irrelevant, 1=related, 2=relevant, 3=perfect answer): """,

}

# ─────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────

def load_fixed_sample(dataset_file=DATASET_FILE, sample_size=SAMPLE_SIZE, seed=SEED):
    df = pd.read_csv(dataset_file)
    per_level = max(1, sample_size // 4)
    sampled = (df.groupby("relevance", group_keys=False)
                 .apply(lambda x: x.sample(min(len(x), per_level + 2), random_state=seed))
                 .reset_index(drop=True))
    if len(sampled) > sample_size:
        sampled = sampled.sample(sample_size, random_state=seed).reset_index(drop=True)
    return sampled


def kappa_for_df(df):
    """Return (unweighted, quadratic-weighted) kappa for a judged dataframe."""
    valid = df.dropna(subset=["llm_relevance"])
    if len(valid) < 5:
        return np.nan, np.nan
    gt  = valid["relevance"].astype(int).tolist()
    llm = valid["llm_relevance"].astype(int).tolist()
    try:
        k_u = cohen_kappa_score(gt, llm)
        k_w = cohen_kappa_score(gt, llm, weights="quadratic")
    except Exception:
        k_u, k_w = np.nan, np.nan
    return k_u, k_w


def run_prompt(judge, prompt_name, prompt_text, sample_df):
    """Judge all pairs for one prompt using a thread pool — one API call per thread."""
    cache_file = os.path.join(OUT_DIR, f"{prompt_name}_judgments.csv")
    if os.path.exists(cache_file):
        df = pd.read_csv(cache_file)
        valid = df["llm_relevance"].notna().sum()
        if valid == len(sample_df):
            print(f"  [cached] {prompt_name} — {valid}/{len(sample_df)} judgments")
            return df

    # Set the prompt once — judge_single_pair only reads it, never writes it,
    # so sharing across threads within one prompt is safe.
    judge.prompt_template = prompt_text
    df = sample_df.copy()
    df["llm_relevance"] = None

    def _call(args):
        idx, query, doc = args
        return idx, judge.judge_single_pair(query, doc)

    tasks = [(idx, row["query"], row["document"]) for idx, row in df.iterrows()]

    from tqdm import tqdm
    with ThreadPoolExecutor(max_workers=PAIR_WORKERS) as pool:
        futures = {pool.submit(_call, t): t[0] for t in tasks}
        with tqdm(total=len(futures), desc=f"  {prompt_name}", leave=False) as pbar:
            for fut in as_completed(futures):
                idx, score = fut.result()
                df.at[idx, "llm_relevance"] = score
                pbar.update(1)

    df.to_csv(cache_file, index=False)
    return df


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    print(f"=== Prompt Sensitivity Analysis ===")
    print(f"Model: {MODEL}  |  Sample size: {SAMPLE_SIZE}  |  Prompts: {len(PROMPTS)}\n")

    # Load fixed sample once
    sample_df = load_fixed_sample()
    print(f"Fixed sample: {len(sample_df)} pairs, "
          f"{sample_df['query_id'].nunique()} queries, "
          f"relevance dist: {dict(sample_df['relevance'].value_counts().sort_index())}\n")

    # Initialise judge (prompt will be overridden per run)
    judge = LLMJudge(model=MODEL)

    # Run all prompts
    results = []  # list of dicts
    for i, (name, prompt_text) in enumerate(PROMPTS.items(), 1):
        print(f"[{i:02d}/{len(PROMPTS)}] {name}")
        judged_df = run_prompt(judge, name, prompt_text, sample_df)
        k_u, k_w = kappa_for_df(judged_df)
        n_valid = judged_df["llm_relevance"].notna().sum()
        acc = (judged_df.dropna(subset=["llm_relevance"])
                        .eval("relevance == llm_relevance")
                        .mean())
        print(f"  κ_unweighted={k_u:.3f}  κ_quadratic={k_w:.3f}  acc={acc:.3f}  "
              f"valid={n_valid}/{len(sample_df)}")
        results.append({
            "prompt":        name,
            "kappa_unw":     k_u,
            "kappa_quad":    k_w,
            "accuracy":      acc,
            "n_valid":       n_valid,
        })

    # Save results table
    results_df = pd.DataFrame(results).sort_values("kappa_quad").reset_index(drop=True)
    results_df.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
    print(f"\n{'Prompt':<30}  {'κ_unw':>7}  {'κ_quad':>7}  {'acc':>6}")
    print("-" * 58)
    for _, row in results_df.iterrows():
        print(f"  {row['prompt']:<28}  {row['kappa_unw']:>7.3f}  {row['kappa_quad']:>7.3f}  {row['accuracy']:>6.3f}")

    # ── PLOT ──────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 6))

    sorted_df = results_df.sort_values("kappa_quad").reset_index(drop=True)
    x = np.arange(len(sorted_df))
    w = 0.55

    bars_w = ax.bar(x, sorted_df["kappa_quad"], width=w,
                    color="#DD8452", alpha=0.85)

    # Add value labels on bars
    for bar in bars_w:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.01, f"{h:.2f}",
                ha="center", va="bottom", fontsize=8, color="#333333")

    # Baseline reference line (P01)
    baseline = results_df[results_df["prompt"] == "P01_baseline"].iloc[0]
    ax.axhline(baseline["kappa_quad"], color="#c0392b", linestyle="--",
               linewidth=1.2, label=f"baseline (P01) = {baseline['kappa_quad']:.3f}")

    ax.axhline(0, color="black", linewidth=0.8, linestyle="-")

    # Shade interpretation bands
    bands = [(-1.0, 0.0, "#ffcccc", "Poor"),
             ( 0.0, 0.2, "#ffe0cc", "Slight"),
             ( 0.2, 0.4, "#ffffcc", "Fair"),
             ( 0.4, 0.6, "#ccffcc", "Moderate"),
             ( 0.6, 0.8, "#ccffee", "Substantial"),
             ( 0.8, 1.0, "#cceeff", "Almost perfect")]
    for lo, hi, color, label in bands:
        ax.axhspan(lo, hi, alpha=0.12, color=color, zorder=0)

    # Short names for x-axis
    short_names = [p.split("_", 1)[1].replace("_", " ") for p in sorted_df["prompt"]]
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=40, ha="right", fontsize=8.5)

    ax.set_ylabel("Cohen's Kappa (quadratic weighted)", fontsize=12)
    ax.set_title(f"Quadratic-Weighted Kappa vs Prompt Paraphrase  ({MODEL}, n={SAMPLE_SIZE})\n"
                 f"Sorted low → high",
                 fontsize=11)
    ax.set_ylim(0.0, 0.75)
    ax.legend(loc="upper left", fontsize=10)

    # Summary stats annotation
    k_vals = sorted_df["kappa_quad"].dropna()
    stats_text = (f"κ_quad:  min={k_vals.min():.3f}  max={k_vals.max():.3f}\n"
                  f"         mean={k_vals.mean():.3f}  std={k_vals.std():.3f}\n"
                  f"         range={k_vals.max()-k_vals.min():.3f}")
    ax.text(0.99, 0.02, stats_text, transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", alpha=0.8))

    plt.tight_layout()
    plot_file = os.path.join(OUT_DIR, "kappa_vs_prompt.png")
    fig.savefig(plot_file, dpi=150, bbox_inches="tight")
    print(f"\n✓ Plot saved to {plot_file}")

    # Print key takeaways
    best  = sorted_df.iloc[-1]
    worst = sorted_df.iloc[0]
    print(f"\nKey takeaways:")
    print(f"  Best  prompt: {best['prompt']}  (κ_quad={best['kappa_quad']:.3f})")
    print(f"  Worst prompt: {worst['prompt']}  (κ_quad={worst['kappa_quad']:.3f})")
    print(f"  Range (quadratic κ): {k_vals.max()-k_vals.min():.3f}")
    print(f"  Std  (quadratic κ): {k_vals.std():.3f}")


if __name__ == "__main__":
    main()
