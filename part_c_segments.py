"""Part C -- segments, spend model and revenue at risk.

Run: python part_c_segments.py
Reads data/clean/subscribers.csv (Part A) and outputs/test_scores.csv (Part B).
Writes outputs/segments.csv, outputs/retention_priority.csv and outputs/spend_model.joblib.
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import OUT, RANDOM_STATE, load_clean

SEG_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
VIEW_COLS = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
SPEND_X = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
           "sports_hours_per_week", "channels_watched", "support_calls_90d"]
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
FINAL_K = 4


def section(title):
    """Print a visible section header."""
    print(f"\n=== {title} ===")


def name_segments(profile):
    """Give each cluster a business name and action from its profile (cluster ids carry no order)."""
    names = {}
    premium = profile["mean_monthly_recharge"].idxmax()
    at_risk = profile["churn_rate"].idxmax()
    names[premium] = ("Premium", "Protect with priority service and HD/sports upsell; avoid discounting.")
    names[at_risk] = ("At-Risk", "Onboarding care in the first months: auto-renew setup, plan-fit call, "
                                 "early retention offers.")
    rest = [c for c in profile.index if c not in names]
    # of the remaining two, the one with longer tenure and more viewing is the loyal core
    loyal = max(rest, key=lambda c: profile.loc[c, "mean_tenure"])
    names[loyal] = ("Loyal Heavy Viewers", "Reward loyalty (add-on trials, renewal reminders); upsell to HD.")
    for c in rest:
        if c != loyal:
            names[c] = ("Budget Light Viewers", "Keep costs low: cheap add-ons, UPI auto-renew nudges; "
                                                "avoid costly offers.")
    return names


def main():
    """Run the whole of Part C."""
    subs, _ = load_clean()

    # ---- C1 K-means
    section("C1 K-means K=2..8")
    scaler = StandardScaler().fit(subs[SEG_COLS])
    Z = scaler.transform(subs[SEG_COLS])
    rows, fitted = [], {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Z)
        fitted[k] = km
        rows.append({"K": k, "inertia": round(km.inertia_, 1), "silhouette": round(silhouette_score(Z, km.labels_), 3)})
    print(pd.DataFrame(rows).to_string(index=False))

    # ---- C2 profile, name, assign
    section(f"C2 profile for K={FINAL_K}")
    km = fitted[FINAL_K]
    subs["segment_id"] = km.labels_
    profile = subs.groupby("segment_id").agg(size=("subscriber_id", "size"),
                                             mean_tenure=("tenure_months", "mean"),
                                             mean_hours=("hours_watched_per_week", "mean"),
                                             mean_monthly_recharge=("monthly_recharge_inr", "mean"),
                                             churn_rate=("churned", "mean")).round(3)
    names = name_segments(profile)
    profile["segment_name"] = [names[c][0] for c in profile.index]
    profile["action"] = [names[c][1] for c in profile.index]
    print(profile.drop(columns="action").to_string())
    for c in profile.index:
        print(f"  {c} {names[c][0]}: {names[c][1]}")
    subs["segment_name"] = subs["segment_id"].map({c: names[c][0] for c in names})
    os.makedirs(OUT, exist_ok=True)
    subs[["subscriber_id", "segment_id", "segment_name"]].to_csv(os.path.join(OUT, "segments.csv"), index=False)
    print("wrote outputs/segments.csv rows:", len(subs))

    section("C2 assign a new subscriber by hand")
    new = pd.DataFrame([{"tenure_months": 4, "hours_watched_per_week": 15, "monthly_recharge_inr": 520}])
    z = scaler.transform(new[SEG_COLS])[0]
    print("scaled:", np.round(z, 3))
    dist = np.sqrt(((km.cluster_centers_ - z) ** 2).sum(axis=1))
    for c, d in sorted(enumerate(dist), key=lambda x: x[1]):
        print(f"  centroid {c} ({names[c][0]}): distance {d:.3f}")
    nearest = int(np.argmin(dist))
    pred = int(km.predict(scaler.transform(new[SEG_COLS]))[0])
    print(f"hand-computed nearest = {nearest} ({names[nearest][0]}); kmeans.predict = {pred}; agree = {nearest == pred}")

    # ---- C3a correlation
    section("C3a correlation of viewing columns")
    corr = subs[VIEW_COLS].corr().round(3)
    print(corr.to_string())
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(VIEW_COLS) for b in VIEW_COLS[i + 1:]]
    for a, b, v in sorted(pairs, key=lambda x: -abs(x[2])):
        print(f"  {a} - {b}: {v:.3f} {'> 0.9' if abs(v) > 0.9 else ''}")

    # ---- C3b spend model
    section("C3b spend model (stayers only)")
    stay = subs[subs["churned"] == 0].dropna(subset=["next_cycle_recharge_inr"])
    X, y = stay[SPEND_X], stay["next_cycle_recharge_inr"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    print("train rows", len(X_train), "test rows", len(X_test))
    models = {}
    models["LinearRegression"] = (Pipeline([("scale", StandardScaler()), ("reg", LinearRegression())]).fit(X_train, y_train), None)
    for name, est in [("Ridge", Ridge()), ("Lasso", Lasso(max_iter=10000))]:
        g = GridSearchCV(Pipeline([("scale", StandardScaler()), ("reg", est)]), {"reg__alpha": ALPHAS},
                         cv=5, scoring="r2").fit(X_train, y_train)
        models[name] = (g.best_estimator_, g)
    rows = []
    for name, (m, g) in models.items():
        cv_r2 = g.best_score_ if g is not None else cross_val_score(
            Pipeline([("scale", StandardScaler()), ("reg", LinearRegression())]), X_train, y_train, cv=5, scoring="r2").mean()
        p = m.predict(X_test)
        rows.append({"model": name, "best_alpha": g.best_params_["reg__alpha"] if g else "-",
                     "cv_r2": round(cv_r2, 4), "test_r2": round(r2_score(y_test, p), 4),
                     "test_mae": round(mean_absolute_error(y_test, p), 2),
                     "test_rmse": round(float(np.sqrt(mean_squared_error(y_test, p))), 2)})
    print(pd.DataFrame(rows).to_string(index=False))

    section("C3c coefficients (standardised)")
    coefs = pd.DataFrame({n: m.named_steps["reg"].coef_ for n, (m, _) in models.items()}, index=SPEND_X).round(3)
    print(coefs.to_string())
    print("Lasso zero coefficients:", [c for c, v in zip(SPEND_X, models["Lasso"][0].named_steps["reg"].coef_) if v == 0])

    section("C3d stability of hours_watched_per_week coefficient")
    j = SPEND_X.index("hours_watched_per_week")
    lin_c, rid_c = [], []
    for k in range(5):
        Xs = X_train.sample(frac=0.8, random_state=k)
        ys = y_train.loc[Xs.index]
        lin_c.append(Pipeline([("scale", StandardScaler()), ("reg", LinearRegression())]).fit(Xs, ys).named_steps["reg"].coef_[j])
        rid_c.append(Pipeline([("scale", StandardScaler()), ("reg", Ridge(alpha=30))]).fit(Xs, ys).named_steps["reg"].coef_[j])
    print("linear coefs:", np.round(lin_c, 3), "| ridge coefs:", np.round(rid_c, 3))
    print(f"std ddof=0: linear {np.std(lin_c):.3f} vs ridge {np.std(rid_c):.3f}")
    print(f"std ddof=1: linear {np.std(lin_c, ddof=1):.3f} vs ridge {np.std(rid_c, ddof=1):.3f}")

    # ---- C4 revenue at risk
    section("C4 revenue at risk (test subscribers)")
    ridge = models["Ridge"][0]
    joblib.dump(ridge, os.path.join(OUT, "spend_model.joblib"))
    scores = pd.read_csv(os.path.join(OUT, "test_scores.csv"))
    t = scores.merge(subs[["subscriber_id", "segment_name"] + SPEND_X], on="subscriber_id")
    t["predicted_next_recharge_inr"] = ridge.predict(t[SPEND_X]).round(2)
    t["revenue_at_risk_inr"] = (t["churn_probability"] * t["predicted_next_recharge_inr"]).round(2)
    top = t.sort_values("revenue_at_risk_inr", ascending=False).head(15)[
        ["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr",
         "segment_name", "churned"]]
    top.to_csv(os.path.join(OUT, "retention_priority.csv"), index=False)
    print(top.round(3).to_string(index=False))
    print(f"sum revenue at risk (top 15): INR {top['revenue_at_risk_inr'].sum():,.2f}; "
          f"actually churned: {int(top['churned'].sum())} of 15")


if __name__ == "__main__":
    main()
