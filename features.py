"""Shared paths, feature lists and the feature-building function.

Both part_b_churn.py (training) and copilot.py (re-scoring one subscriber)
import build_features from here, so the model always sees features built
exactly the same way.
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data", "raw")
CLEAN = os.path.join(ROOT, "data", "clean")
POLICIES = os.path.join(ROOT, "data", "policies")
DB_PATH = os.path.join(ROOT, "data", "tataplay.db")
OUT = os.path.join(ROOT, "outputs")
SQL_PATH = os.path.join(ROOT, "sql", "queries.sql")

SNAPSHOT = pd.Timestamp("2026-03-31")
RANDOM_STATE = 42

NUMERIC = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr",
           "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
           "channels_watched", "support_calls_90d", "n_success_6m", "n_failed_6m",
           "recency_days"]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUMERIC + CATEGORICAL
LEAKY_NUMERIC = ["next_cycle_recharge_inr"]
LEAKY_CATEGORICAL = ["closure_request_logged"]
TARGET = "churned"

# Cost assumptions given by the business (INR)
COST_MISSED_CHURNER = 1200
COST_NEEDLESS_OFFER = 300


def recharge_features(recharges, snapshot=SNAPSHOT):
    """Compute n_success_6m, n_failed_6m and recency_days per subscriber.

    recharges: clean recharges with subscriber_id, recharge_date, status.
    Only rows dated on or before the snapshot are used. Returns a frame
    indexed by subscriber_id. recency_days is NaN when a subscriber has no
    successful recharge.
    """
    r = recharges.copy()
    r["recharge_date"] = pd.to_datetime(r["recharge_date"])
    r = r[r["recharge_date"] <= snapshot]
    succ = r[r["status"] == "success"]
    out = pd.DataFrame({
        "n_success_6m": succ.groupby("subscriber_id").size(),
        "n_failed_6m": r[r["status"] == "failed"].groupby("subscriber_id").size(),
        "recency_days": (snapshot - succ.groupby("subscriber_id")["recharge_date"].max()).dt.days,
    })
    return out


def build_features(subscribers, recharges, snapshot=SNAPSHOT):
    """Join the three recharge features to each subscriber row.

    Subscribers without recharge rows get 0 for both counts (a SQL NULL sum
    is treated as 0); recency_days stays missing when there is no successful
    recharge. Python None values (e.g. from SQLite) are turned into NaN so the
    pipeline imputes them instead of treating None as a category.
    """
    feats = recharge_features(recharges, snapshot)
    df = subscribers.merge(feats, left_on="subscriber_id", right_index=True, how="left")
    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)
    df = df.replace({None: np.nan})
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df


def load_clean():
    """Read the clean subscribers and recharges written by Part A."""
    subs = pd.read_csv(os.path.join(CLEAN, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(CLEAN, "recharges.csv"), parse_dates=["recharge_date"])
    return subs, rech


def load_sql(name, path=SQL_PATH):
    """Return the SQL text that follows the marker line `-- name: <name>` in sql/queries.sql."""
    blocks, current = {}, None
    with open(path) as f:
        for line in f:
            if line.strip().startswith("-- name:"):
                current = line.split(":", 1)[1].strip()
                blocks[current] = []
            elif current:
                blocks[current].append(line)
    return "".join(blocks[name]).strip().rstrip(";")
