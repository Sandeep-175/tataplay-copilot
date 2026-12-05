"""Part B -- churn prediction you can trust.

Run: python part_b_churn.py
Reads data/clean/*.csv (Part A). Writes outputs/churn_model.joblib and outputs/test_scores.csv.
Order of use of the three sets: train (fit everything) -> validation (compare models, pick
thresholds, pick the model) -> test (used once, at the very end).
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import (CATEGORICAL, COST_MISSED_CHURNER, COST_NEEDLESS_OFFER, FEATURES, LEAKY_CATEGORICAL,
                      LEAKY_NUMERIC, NUMERIC, OUT, RANDOM_STATE, TARGET, build_features, load_clean)

THRESHOLDS = np.round(np.arange(0.10, 0.9001, 0.05), 2)


def section(title):
    """Print a visible section header."""
    print(f"\n=== {title} ===")


def make_preprocessor(numeric=NUMERIC, categorical=CATEGORICAL):
    """Median-impute + scale numeric columns; mode-impute + one-hot encode categorical columns."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)])


def make_pipe(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """Wrap a classifier in a pipeline that starts with the preprocessor."""
    return Pipeline([("prep", make_preprocessor(numeric, categorical)), ("clf", model)])


def churn_metrics(y_true, y_pred):
    """Accuracy, precision, recall and F1 of the churn class (1)."""
    return {"accuracy": round(accuracy_score(y_true, y_pred), 3),
            "precision": round(precision_score(y_true, y_pred, zero_division=0), 3),
            "recall": round(recall_score(y_true, y_pred, zero_division=0), 3),
            "f1": round(f1_score(y_true, y_pred, zero_division=0), 3)}


def cost(y_true, y_pred):
    """Business cost: 1,200 per missed churner + 300 per needless offer."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(COST_MISSED_CHURNER * fn + COST_NEEDLESS_OFFER * fp)


def cost_curve(y_true, proba):
    """Cost for every threshold 0.10..0.90 (step 0.05)."""
    return pd.Series({t: cost(y_true, (proba >= t).astype(int)) for t in THRESHOLDS})


def main():
    """Run the whole of Part B."""
    os.makedirs(OUT, exist_ok=True)
    subs, rech = load_clean()
    df = build_features(subs, rech)

    section("B1 class balance")
    print(f"churners {int(df[TARGET].sum())} of {len(df)} ({df[TARGET].mean() * 100:.2f}%)")

    section("B2a modelling table")
    print("recency_days missing:", int(df["recency_days"].isna().sum()),
          "| numeric features:", len(NUMERIC), "| categorical features:", len(CATEGORICAL))

    # ---- B2b three-way split
    X = df[FEATURES + LEAKY_NUMERIC + LEAKY_CATEGORICAL + ["subscriber_id"]]
    y = df[TARGET]
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, stratify=y_rest,
                                                      random_state=RANDOM_STATE)
    section("B2b split")
    for n, yy in [("train", y_train), ("validation", y_val), ("test", y_test)]:
        print(f"{n}: {len(yy)} rows, {int(yy.sum())} churners")

    # ---- B2c leakage experiment
    section("B2c leakage experiment (validation)")
    leaky = make_pipe(RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
                      NUMERIC + LEAKY_NUMERIC, CATEGORICAL + LEAKY_CATEGORICAL).fit(X_train, y_train)
    clean_rf = make_pipe(RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)).fit(X_train, y_train)
    for name, m in [("with leakage", leaky), ("without leakage", clean_rf)]:
        p = m.predict(X_val)
        print(f"{name}: accuracy {accuracy_score(y_val, p):.3f}, churn F1 {f1_score(y_val, p):.3f}")

    # From here on only the 16 legitimate features are used
    X_train, X_val, X_test = X_train[FEATURES + ["subscriber_id"]], X_val[FEATURES + ["subscriber_id"]], \
        X_test[FEATURES + ["subscriber_id"]]

    # ---- B3 preprocessing
    section("B3 preprocessing (fitted on train only)")
    prep = make_preprocessor().fit(X_train)
    Xt = prep.transform(X_train)
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
    num_imp = prep.named_transformers_["num"].named_steps["impute"]
    scaler = prep.named_transformers_["num"].named_steps["scale"]
    print("output columns:", Xt.shape[1])
    print("learned median age:", num_imp.statistics_[NUMERIC.index("age")])
    print(f"scaler mean tenure_months: {scaler.mean_[NUMERIC.index('tenure_months')]:.2f} "
          f"vs full-data mean {df['tenure_months'].mean():.2f}")
    for part in (X_train, X_val, X_test):
        arr = prep.transform(part)
        arr = arr.toarray() if hasattr(arr, "toarray") else arr
        assert not np.isnan(arr).any()
    print("no missing values after transform: True")

    # ---- B4 baselines and simple models
    section("B4 baseline and simple models (validation)")
    base = np.zeros(len(y_val), dtype=int)
    print(f"majority baseline: accuracy {accuracy_score(y_val, base):.3f}, F1 {f1_score(y_val, base, zero_division=0):.3f}")
    lr = make_pipe(LogisticRegression(max_iter=1000)).fit(X_train, y_train)
    print("logistic regression:", churn_metrics(y_val, lr.predict(X_val)))
    dt = make_pipe(DecisionTreeClassifier(random_state=RANDOM_STATE)).fit(X_train, y_train)
    for name, m in [("decision tree (unrestricted)", dt), ("random forest (default)", clean_rf)]:
        print(f"{name}: train accuracy {accuracy_score(y_train, m.predict(X_train)):.3f}, "
              f"validation F1 {f1_score(y_val, m.predict(X_val)):.3f}")
    rows = []
    for d in range(1, 11):
        m = make_pipe(DecisionTreeClassifier(max_depth=d, random_state=RANDOM_STATE)).fit(X_train, y_train)
        rows.append({"max_depth": d, "train_accuracy": round(accuracy_score(y_train, m.predict(X_train)), 3),
                     "val_f1": round(f1_score(y_val, m.predict(X_val)), 3)})
    sweep = pd.DataFrame(rows)
    print(sweep.to_string(index=False))
    print("best depth by validation F1:", int(sweep.loc[sweep["val_f1"].idxmax(), "max_depth"]))

    # ---- B5 cross-validated tuning on train only
    section("B5 grid search (5-fold stratified CV on train)")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    lr_grid = GridSearchCV(make_pipe(LogisticRegression(max_iter=1000)),
                           {"clf__C": [0.01, 0.1, 1, 10, 100]}, cv=cv, scoring="f1").fit(X_train, y_train)
    rf_params = {"clf__n_estimators": [50, 100, 150], "clf__max_depth": [3, 4, 5, 6, 8],
                 "clf__max_features": [3, 4, 5]}
    rf_grid = GridSearchCV(make_pipe(RandomForestClassifier(random_state=RANDOM_STATE)),
                           rf_params, cv=cv, scoring="f1").fit(X_train, y_train)
    for name, g in [("logistic regression", lr_grid), ("random forest", rf_grid)]:
        res = pd.DataFrame(g.cv_results_)
        n_comb = len(res)
        print(f"{name}: combinations {n_comb}, fits {n_comb * cv.get_n_splits()}, best {g.best_params_}, "
              f"CV F1 {g.best_score_:.3f} (std {res.loc[g.best_index_, 'std_test_score']:.3f})")
        if name == "logistic regression":
            print(res[["param_clf__C", "mean_test_score", "std_test_score"]].round(3).to_string(index=False))

    # ---- B6 threshold by validation cost, then test once
    section("B6 cost-based threshold (validation)")
    models = {"random_forest": rf_grid.best_estimator_, "logistic_regression": lr_grid.best_estimator_}
    chosen = {}
    curves = {}
    for name, m in models.items():
        curve = cost_curve(y_val, m.predict_proba(X_val)[:, 1])
        curves[name] = curve
        t = float(curve.idxmin())
        chosen[name] = {"threshold": t, "val_cost": int(curve.min())}
        print(f"{name}: best threshold {t:.2f}, validation cost INR {int(curve.min()):,}")
    print(pd.DataFrame(curves).to_string())
    selected = min(chosen, key=lambda k: chosen[k]["val_cost"])
    print("selected by validation cost:", selected)

    section("B6 test set (used once)")
    n_churn_test = int(y_test.sum())
    print(f"no action: INR {COST_MISSED_CHURNER * n_churn_test:,} | offer everybody: "
          f"INR {COST_NEEDLESS_OFFER * (len(y_test) - n_churn_test):,}")
    test_report = {}
    for name, m in models.items():
        pred = (m.predict_proba(X_test)[:, 1] >= chosen[name]["threshold"]).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        r = {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp), **churn_metrics(y_test, pred),
             "cost": cost(y_test, pred)}
        r["cost_pct_of_no_action"] = round(100 * r["cost"] / (COST_MISSED_CHURNER * n_churn_test), 1)
        test_report[name] = r
        print(name, r)
    sel = test_report[selected]
    assert sel["cost"] <= 0.6 * COST_MISSED_CHURNER * n_churn_test and sel["recall"] >= 0.55 and sel["f1"] >= 0.50

    # ---- B7 explain, persist, score
    section("B7a explanation")
    rf_best = rf_grid.best_estimator_
    names = rf_best.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(rf_best.named_steps["clf"].feature_importances_, index=names).sort_values(ascending=False)
    print("random forest top 5 importances:\n" + imp.head(5).round(3).to_string())
    lr_best = lr_grid.best_estimator_
    coef = pd.Series(lr_best.named_steps["clf"].coef_[0], index=lr_best.named_steps["prep"].get_feature_names_out())
    print("logistic regression coefficients (numeric, standardised):\n" +
          coef[[f"num__{c}" for c in NUMERIC]].round(3).sort_values().to_string())

    section("B7b persist and reload")
    model = models[selected]
    path = os.path.join(OUT, "churn_model.joblib")
    joblib.dump(model, path)
    reloaded = joblib.load(path)
    p_orig = model.predict_proba(X_test)[:, 1]
    p_new = reloaded.predict_proba(X_test)[:, 1]
    same = np.array_equal(p_orig, p_new) and np.array_equal(
        (p_orig >= chosen[selected]["threshold"]), (p_new >= chosen[selected]["threshold"]))
    print("reloaded model reproduces test predictions exactly:", same)
    with open(os.path.join(OUT, "churn_model_meta.json"), "w") as f:
        json.dump({"selected_model": selected, "threshold": chosen[selected]["threshold"],
                   "features": FEATURES}, f, indent=2)

    section("B7c test scores")
    scores = pd.DataFrame({"subscriber_id": X_test["subscriber_id"].values,
                           "churn_probability": p_orig, "churned": y_test.values})
    scores.to_csv(os.path.join(OUT, "test_scores.csv"), index=False)
    print("wrote outputs/test_scores.csv rows:", len(scores))


if __name__ == "__main__":
    main()
