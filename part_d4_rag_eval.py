"""Part D task 4 -- evaluate retrieval and grounded answers on policy_eval.csv.

Run: python part_d4_rag_eval.py
Writes outputs/rag_eval.csv. The first run downloads all-MiniLM-L6-v2 (about 90 MB) once.
"""
import os
import re

import mock_llm
import numpy as np
import pandas as pd

from features import OUT, RAW
from llm_client import reset_stats
from rag import (FALLBACK, THRESHOLD, answer, answer_ungrounded, build_collection, chunk_text, embedding_name,
                 load_policies, retrieve)


def words(text):
    """Lower-case words minus the mock's stop-word list."""
    return set(re.findall(r"[a-z]+", text.lower())) - mock_llm.STOP


def keyword_top1(question, policies):
    """File sharing the most words with the question; ties go to the alphabetically first file."""
    q = words(question)
    scores = {f: len(q & words(t)) for f, t in policies.items()}
    return sorted(scores, key=lambda f: (-scores[f], f))[0]


def main():
    """Run the chunking report, retrieval evaluation, grounded/ungrounded answers and the chunk-size test."""
    print("embedding function:", embedding_name())
    policies = load_policies()
    print("chunks 400/60:", {f: len(chunk_text(t)) for f, t in policies.items()},
          "total", sum(len(chunk_text(t)) for t in policies.values()))

    ev = pd.read_csv(os.path.join(RAW, "policy_eval.csv"), keep_default_na=False)
    ans_mask = ev["expected_file"] != ""
    col = build_collection(400, 60)

    mock_llm.reset()
    reset_stats()
    rows = []
    for q, ef, fact in zip(ev["question"], ev["expected_file"], ev["expected_fact"]):
        hits = retrieve(q, 3, col)
        g = answer(q, THRESHOLD, col)
        rows.append({"question": q, "expected_file": ef, "top1_source": hits[0]["source"],
                     "top1_similarity": hits[0]["similarity"],
                     "hit_at_3": bool(ef) and ef in [h["source"] for h in hits],
                     "grounded_answer": g["answer"], "_fact": fact, "_called": g["called_model"],
                     "_keyword": keyword_top1(q, policies) if ef else ""})
    mock_llm.reset()
    for r in rows:
        r["ungrounded_answer"] = answer_ungrounded(r["question"])
    df = pd.DataFrame(rows)

    a, u = df[ans_mask.values], df[~ans_mask.values]
    print(f"\nanswerable: top-3 file hits {int(a['hit_at_3'].sum())}/12, "
          f"top-1 file correct {int((a['top1_source'] == a['expected_file']).sum())}/12")
    print(f"answerable top-1 similarity: {a['top1_similarity'].min():.3f} to {a['top1_similarity'].max():.3f} "
          f"(mean {a['top1_similarity'].mean():.3f})")
    print("unanswerable top-1 similarity:", [round(x, 3) for x in u["top1_similarity"]])
    lo, hi = a["top1_similarity"].min(), u["top1_similarity"].max()
    print(f"suggested threshold (midpoint) {(lo + hi) / 2:.3f}; window {lo - hi:.3f}; used {THRESHOLD}")
    print(f"keyword baseline top-1 correct: {int((a['_keyword'] == a['expected_file']).sum())}/12")
    print(df[["question", "expected_file", "top1_source", "top1_similarity", "_keyword"]].to_string(index=False))

    contains = [str(f) in str(g) for f, g in zip(a["_fact"], a["grounded_answer"])]
    print(f"\ngrounded answers containing the expected fact: {sum(contains)}/12")
    print(f"unanswerable questions given the fallback: {int((u['grounded_answer'] == FALLBACK).sum())}/4")
    print("distinct ungrounded answers:", df["ungrounded_answer"].nunique(), "->", df["ungrounded_answer"].iloc[0])
    for _, r in a.iterrows():
        print(f"  [{r['_fact']}] {' '.join(str(r['grounded_answer']).split())}")

    os.makedirs(OUT, exist_ok=True)
    df[["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "grounded_answer",
        "ungrounded_answer"]].to_csv(os.path.join(OUT, "rag_eval.csv"), index=False)

    # ---- (e) smaller chunks
    print("\n--- chunk size 200 / overlap 30 ---")
    small = build_collection(200, 30)
    print("chunks:", small.count())
    mock_llm.reset()
    in_top3, ans_thr, ans_nothr = 0, 0, 0
    for q, fact in zip(ev.loc[ans_mask, "question"], ev.loc[ans_mask, "expected_fact"]):
        hits = retrieve(q, 3, small)
        in_top3 += any(fact in h["text"] for h in hits)
        ans_thr += fact in answer(q, THRESHOLD, small)["answer"]
        ans_nothr += fact in answer(q, -1.0, small)["answer"]
    print(f"expected fact inside the top-3 chunks: {in_top3}/12")
    print(f"grounded answers containing the fact: {ans_thr}/12 with the threshold, {ans_nothr}/12 without it")
    big_top3 = sum(any(f in h["text"] for h in retrieve(q, 3, col))
                   for q, f in zip(ev.loc[ans_mask, "question"], ev.loc[ans_mask, "expected_fact"]))
    print(f"(400/60 for comparison: fact inside top-3 chunks {big_top3}/12)")


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()
