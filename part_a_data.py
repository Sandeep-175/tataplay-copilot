"""Part A -- audit the raw exports, clean them, store them in SQLite and run the four queries.

Run: python part_a_data.py
Reads data/raw/*.csv, writes data/clean/*.csv and data/tataplay.db, prints every figure
the README reports. No missing value is filled here (imputation happens in Part B,
inside the pipeline, after the split).
"""
import os
import shutil
import sqlite3

import pandas as pd

from features import CLEAN, DB_PATH, RAW, load_sql

CITY_MAP = {"bangalore": "Bengaluru", "bombay": "Mumbai", "madras": "Chennai",
            "calcutta": "Kolkata", "new delhi": "Delhi", "hyd": "Hyderabad",
            "bengaluru": "Bengaluru", "mumbai": "Mumbai", "chennai": "Chennai",
            "kolkata": "Kolkata", "delhi": "Delhi", "hyderabad": "Hyderabad", "pune": "Pune"}
AUTO_MAP = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}


def section(title):
    """Print a visible section header."""
    print(f"\n=== {title} ===")


def profile(df, name):
    """Print shape, dtypes and missing count / percentage per column."""
    section(f"Audit: {name} shape={df.shape}")
    rep = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(),
                        "missing_pct": (df.isna().mean() * 100).round(2)})
    print(rep.to_string())


def not_plain_number(series):
    """True where a non-blank value cannot be parsed as a number (e.g. 'INR 498')."""
    return series.notna() & pd.to_numeric(series, errors="coerce").isna()


def audit(subs, rech):
    """Print the audit figures for the two raw tables."""
    profile(subs, "subscribers.csv")
    age = pd.to_numeric(subs["age"], errors="coerce")
    print({"rows": len(subs), "exact_duplicate_rows": int(subs.duplicated().sum()),
           "distinct_subscriber_id": subs["subscriber_id"].nunique(),
           "blank_age": int(subs["age"].isna().sum()),
           "age_outside_10_100": int(((age < 10) | (age > 100)).sum()),
           "blank_payment_mode": int(subs["payment_mode"].isna().sum()),
           "raw_city_spellings": subs["city"].nunique(),
           "raw_auto_renew_spellings": subs["auto_renew"].nunique(),
           "blank_next_cycle_recharge_inr": int(subs["next_cycle_recharge_inr"].isna().sum())})
    profile(rech, "recharges.csv")
    print({"rows": len(rech), "exact_duplicate_rows": int(rech.duplicated().sum()),
           "distinct_recharge_id": rech["recharge_id"].nunique(),
           "amount_not_plain_number": int(not_plain_number(rech["amount_inr"]).sum()),
           "raw_status_spellings": rech["status"].nunique(),
           "orphan_subscriber_rows": int((~rech["subscriber_id"].isin(subs["subscriber_id"])).sum())})


def clean_subscribers(subs):
    """Deduplicate, standardise city and auto_renew, blank impossible ages. Returns (df, log)."""
    log = {}
    n0 = len(subs)
    s = subs.drop_duplicates().copy()
    log["exact duplicate rows removed"] = n0 - len(s)
    key = s["city"].str.strip().str.lower()
    s["city"] = key.map(CITY_MAP)
    assert s["city"].notna().all(), "unmapped city spelling"
    log["city values changed (trim/case/alias)"] = int((s["city"] != subs.loc[s.index, "city"]).sum())
    raw_auto = s["auto_renew"].copy()
    s["auto_renew"] = s["auto_renew"].str.strip().str.lower().map(AUTO_MAP)
    log["auto_renew values changed"] = int((s["auto_renew"] != raw_auto).sum())
    s["age"] = pd.to_numeric(s["age"], errors="coerce")
    bad_age = (s["age"] < 10) | (s["age"] > 100)
    log["ages outside 10-100 set to missing"] = int(bad_age.sum())
    s.loc[bad_age, "age"] = float("nan")
    return s, log


def clean_recharges(rech, subs):
    """Deduplicate, drop orphans, lower-case status, fix amounts, parse dates. Returns (df, log)."""
    log = {}
    n0 = len(rech)
    r = rech.drop_duplicates().copy()
    log["exact duplicate rows removed"] = n0 - len(r)
    n1 = len(r)
    r = r[r["subscriber_id"].isin(subs["subscriber_id"])].copy()
    log["rows with unknown subscriber removed"] = n1 - len(r)
    raw_status = r["status"].copy()
    r["status"] = r["status"].str.strip().str.lower()
    log["status values re-cased"] = int((r["status"] != raw_status).sum())
    amt = pd.to_numeric(r["amount_inr"], errors="coerce")
    bad = amt.isna()
    monthly = r["subscriber_id"].map(subs.set_index("subscriber_id")["monthly_recharge_inr"])
    amt[bad] = monthly[bad]
    r["amount_inr"] = amt.astype(int) if (amt % 1 == 0).all() else amt
    log["text amounts rebuilt from monthly_recharge_inr"] = int(bad.sum())
    r["recharge_date"] = pd.to_datetime(r["recharge_date"], format="%Y-%m-%d")
    log["dates parsed"] = len(r)
    return r, log


def main():
    """Run the whole of Part A."""
    subs_raw = pd.read_csv(os.path.join(RAW, "subscribers.csv"))
    rech_raw = pd.read_csv(os.path.join(RAW, "recharges.csv"), dtype={"amount_inr": str})
    audit(subs_raw, rech_raw)

    subs, slog = clean_subscribers(subs_raw)
    section("Clean subscribers")
    print(slog)
    print("rows:", len(subs))
    print(subs["city"].value_counts().to_string())
    print(subs["auto_renew"].value_counts().to_string())
    print("missing age:", int(subs["age"].isna().sum()),
          "| missing payment_mode:", int(subs["payment_mode"].isna().sum()))
    print(f"churned: {int(subs['churned'].sum())} ({subs['churned'].mean() * 100:.2f}%)")

    rech, rlog = clean_recharges(rech_raw, subs)
    section("Clean recharges")
    print(rlog)
    print("rows:", len(rech))
    print(rech["status"].value_counts().to_string())
    print("total successful amount INR:", int(rech.loc[rech["status"] == "success", "amount_inr"].sum()))

    os.makedirs(CLEAN, exist_ok=True)
    subs.to_csv(os.path.join(CLEAN, "subscribers.csv"), index=False)
    out = rech.copy()
    out["recharge_date"] = out["recharge_date"].dt.strftime("%Y-%m-%d")
    out.to_csv(os.path.join(CLEAN, "recharges.csv"), index=False)
    shutil.copyfile(os.path.join(RAW, "plans.csv"), os.path.join(CLEAN, "plans.csv"))
    plans = pd.read_csv(os.path.join(CLEAN, "plans.csv"))

    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    with sqlite3.connect(DB_PATH) as con:
        subs.to_sql("subscribers", con, index=False)
        out.to_sql("recharges", con, index=False)
        plans.to_sql("plans", con, index=False)

        section("Q1 revenue by plan")
        q1 = pd.read_sql(load_sql("Q1_revenue_by_plan"), con)
        print(q1.to_string(index=False))
        succ = rech[rech["status"] == "success"].merge(subs[["subscriber_id", "plan_id"]]).merge(plans)
        check = succ.groupby("plan_name").agg(revenue_inr=("amount_inr", "sum"),
                                              avg_recharge_inr=("amount_inr", "mean"),
                                              subscribers=("subscriber_id", "nunique")).round(2)
        print("pandas check (Premium):", check.loc["Premium"].to_dict())
        assert check.loc["Premium", "revenue_inr"] == q1.set_index("plan_name").loc["Premium", "revenue_inr"]

        section("Q2 never successfully recharged")
        q2 = pd.read_sql(load_sql("Q2_never_recharged"), con)
        print("subscribers:", len(q2), "| with tenure_months = 0:", int((q2["tenure_months"] == 0).sum()))

        section("Q3 ranking within city")
        q3 = pd.read_sql(load_sql("Q3_city_ranking"), con)
        print("RANK()=1 per city:", q3[q3["rnk"] == 1].groupby("city").size().to_dict())
        print("ROW_NUMBER()=1 per city:", q3[q3["row_num"] == 1].groupby("city").size().to_dict())
        print("DENSE_RANK()=1 per city:", q3[q3["dense_rnk"] == 1].groupby("city").size().to_dict())
        print(q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))

        section("Q4 running total TP00010")
        q4 = pd.read_sql(load_sql("Q4_running_total"), con)
        print(q4.to_string(index=False))


if __name__ == "__main__":
    main()
