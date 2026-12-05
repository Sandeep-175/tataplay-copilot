"""Part D task 5 -- the Retention Copilot.

Run: python copilot.py
For each subscriber in outputs/retention_priority.csv: read facts from SQLite (Part A), re-score
with outputs/churn_model.joblib (Part B), read the segment (Part C), retrieve policy chunks (Part D),
ask the model for a JSON brief, validate it with Pydantic + consistency checks, write
outputs/retention_briefs.jsonl.
"""
import json
import os
import sqlite3
from collections import Counter
from typing import Literal

import joblib
import mock_llm
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

from features import DB_PATH, FEATURES, OUT, SNAPSHOT, build_features
from llm_client import STATS, call_llm, reset_stats
from rag import format_context, load_policies, retrieve

MAX_RETRIES = 2
POLICY_FILES = set(load_policies())

SYSTEM = ("RETENTION BRIEF. You write retention briefs for the retention desk. "
          "Reply with one JSON object only, with the keys subscriber_id, risk_band, recommended_action and "
          "policy_source. Use only the policy context below; policy_source must be the file name of the "
          "policy that supports the action.")

ACTIONS = {
    "setup": "Offer an auto-renew setup call and a 7 day grace extension.",
    "loyalty": "Offer a loyalty discount of 15 percent on the next three recharges.",
    "addon": "Offer a free add-on pack for 2 months.",
    "none": "No retention offer applies; keep monitoring the account.",
}


class RetentionBrief(BaseModel):
    """The brief the retention desk receives."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


parser = PydanticOutputParser(pydantic_object=RetentionBrief)
_model = joblib.load(os.path.join(OUT, "churn_model.joblib"))
_priority = pd.read_csv(os.path.join(OUT, "retention_priority.csv")).set_index("subscriber_id")
_segments = pd.read_csv(os.path.join(OUT, "segments.csv")).set_index("subscriber_id")


def risk_band(p):
    """High if p >= 0.40, Medium if p >= 0.20, otherwise Low."""
    return "High" if p >= 0.40 else ("Medium" if p >= 0.20 else "Low")


def expected_action(band, tenure, n_failed):
    """The rule written in retention_offers_policy.txt, in the order the policy applies it."""
    if band != "High":
        return ACTIONS["none"]
    if n_failed >= 3:
        return ACTIONS["setup"]
    if tenure >= 12:
        return ACTIONS["loyalty"]
    return ACTIONS["addon"]


def read_facts(con, sid):
    """Read the subscriber row and recharges with SQL and rebuild the full feature row (shared code)."""
    sub = pd.read_sql("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=(sid,))
    rech = pd.read_sql("SELECT * FROM recharges WHERE subscriber_id = ? AND recharge_date <= ?", con,
                       params=(sid, SNAPSHOT.strftime("%Y-%m-%d")))
    sql_failed = con.execute(
        "SELECT COALESCE(SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END), 0) FROM recharges "
        "WHERE subscriber_id = ? AND recharge_date <= ?", (sid, SNAPSHOT.strftime("%Y-%m-%d"))).fetchone()[0]
    sub = sub.replace({None: np.nan})
    row = build_features(sub, rech)
    assert int(row["n_failed_6m"].iloc[0]) == int(sql_failed)
    return row, int(sub["tenure_months"].iloc[0]), int(sql_failed)


def check_consistency(brief, sid, band):
    """Our own checks on top of the schema. Returns a list of problems (empty when consistent)."""
    problems = []
    if brief.subscriber_id != sid:
        problems.append(f"subscriber_id must be {sid}")
    if brief.risk_band != band:
        problems.append(f"risk_band must be {band}")
    if brief.policy_source not in POLICY_FILES:
        problems.append(f"policy_source must be one of {sorted(POLICY_FILES)}")
    return problems


def build_brief(subscriber_id, con=None):
    """Assemble facts, call the model, validate and return one brief record."""
    own = con is None
    con = con or sqlite3.connect(DB_PATH)
    try:
        row, tenure, n_failed = read_facts(con, subscriber_id)
    finally:
        if own:
            con.close()
    p_file = float(_priority.loc[subscriber_id, "churn_probability"])
    p_model = float(_model.predict_proba(row[FEATURES])[:, 1][0])
    assert round(p_file, 4) == round(p_model, 4), (subscriber_id, p_file, p_model)
    band = risk_band(p_file)
    segment = _segments.loc[subscriber_id, "segment_name"]
    query = f"retention offer for a {band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges"
    hits = retrieve(query, 3)
    user = (f"FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {band}\ntenure_months: {int(tenure)}\n"
            f"failed_recharges_6m: {int(n_failed)}\nsegment: {segment}\n\n"
            f"POLICY CONTEXT:\n{format_context(hits)}")
    history = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    brief, status, attempts = None, "manual_review", 0
    for attempt in range(1, MAX_RETRIES + 2):
        attempts = attempt
        reply = call_llm(history)
        try:
            cand = parser.parse(reply)
            problems = check_consistency(cand, subscriber_id, band)
            if problems:
                raise OutputParserException("; ".join(problems))
            brief, status = cand, "valid"
            break
        except OutputParserException as e:
            history = history + [{"role": "assistant", "content": reply},
                                 {"role": "user", "content": f"VALIDATION ERROR: {e}"}]
    return {"facts": {"subscriber_id": subscriber_id, "risk_band": band, "churn_probability": round(p_file, 4),
                      "rescored_probability": round(p_model, 4), "tenure_months": tenure,
                      "failed_recharges_6m": n_failed, "segment": segment,
                      "retrieved_sources": [h["source"] for h in hits]},
            "status": status, "attempts": attempts,
            "brief": json.loads(brief.model_dump_json()) if brief else None,
            "follows_rule": bool(brief) and brief.recommended_action == expected_action(band, tenure, n_failed)}


def main():
    """Write briefs for the 15 priority subscribers and print the summary tables."""
    mock_llm.reset()
    reset_stats()
    out = []
    with sqlite3.connect(DB_PATH) as con:
        for sid in _priority.index:
            out.append(build_brief(sid, con))
    with open(os.path.join(OUT, "retention_briefs.jsonl"), "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    valid = [r for r in out if r["status"] == "valid"]
    print(f"valid briefs: {len(valid)}/{len(out)} | follow the rule: {sum(r['follows_rule'] for r in out)} | "
          f"rate limits recovered: {STATS['rate_limited_recovered']}")
    print("per risk band:", dict(Counter(r["facts"]["risk_band"] for r in out)))
    print("per action:", dict(Counter(r["brief"]["recommended_action"] for r in valid)))
    print("policy sources:", dict(Counter(r["brief"]["policy_source"] for r in valid)))
    tbl = pd.DataFrame([{**{k: r["facts"][k] for k in ("subscriber_id", "churn_probability", "risk_band",
                                                         "tenure_months", "failed_recharges_6m", "segment")},
                         "action": r["brief"]["recommended_action"] if r["brief"] else None,
                         "rule_ok": r["follows_rule"]} for r in out])
    print(tbl.to_string(index=False))


if __name__ == "__main__":
    main()
