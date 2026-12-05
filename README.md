# Tata Play Subscriber Retention & Support Copilot

## Overview

One repository, four connected Parts, built on synthetic data (all values in INR; nothing here is real Tata Play data, policy or pricing).

| Part | What it does | Script | Key outputs |
|---|---|---|---|
| A | Audits the raw exports, cleans them, stores them in SQLite, runs four SQL queries | `part_a_data.py`, `sql/queries.sql` | `data/clean/*.csv`, `data/tataplay.db` |
| B | Predicts April-2026 churn without leakage, tunes with CV, picks the alert threshold by business cost | `part_b_churn.py`, `features.py` | `outputs/churn_model.joblib`, `outputs/test_scores.csv` |
| C | K-means segments, a Ridge/Lasso spend model, revenue-at-risk priority list | `part_c_segments.py` | `outputs/segments.csv`, `outputs/retention_priority.csv` |
| D | Chat client, few-shot ticket classifier, validated extraction, RAG policy assistant, retention briefs | `llm_client.py`, `part_d1_client_demo.py`, `part_d2_classify.py`, `part_d3_extract.py`, `rag.py`, `part_d4_rag_eval.py`, `copilot.py` | `outputs/ticket_classification.csv`, `outputs/ticket_extractions.jsonl`, `outputs/rag_eval.csv`, `outputs/retention_briefs.jsonl` |

Every Part reads what the previous Part wrote. `features.py` holds the shared paths, feature lists and the `build_features` function used both to train the churn model (Part B) and to re-score a subscriber in the Copilot (Part D). `generate_data.py` and `mock_llm.py` are the supplied files, committed unmodified. Every language-model call goes through the offline `mock_llm.py`; no key, account or paid service is needed.

**Versions used:** Python 3.11, pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, joblib 1.6.0, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, sentence-transformers 6.3.0 (full lock in `requirements.txt`; torch 2.15.0 on an Apple Silicon Mac). The printed output of every script from this run is kept in `logs/`. Embedding function: `SentenceTransformerEmbeddingFunction("all-MiniLM-L6-v2")` (set `EMBEDDING=onnx` to use Chroma's `ONNXMiniLM_L6_V2` instead; it gives the same numbers to within 0.001).

**Optional live mode.** `call_llm` uses the mock by default. Setting the environment variable `LLM_MODE=live` makes the same function send the same payload with `requests.post` to the real OpenRouter chat-completions endpoint, reading the key from `OPENROUTER_API_KEY` (put it in a `.env` file, which `.gitignore` excludes; `.env.example` shows the variable names). `LLM_MODEL` can override the model name. No key appears anywhere in the code, and no live call is needed to reproduce anything below.

## Reproduce

Run from the repository root (on Windows use `.venv\Scripts\activate` in step 2).

1. `python -m venv .venv`
2. `source .venv/bin/activate`
3. `pip install -r requirements.txt`
4. `python generate_data.py` (last line: `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`)
5. `python part_a_data.py`
6. `python part_b_churn.py`
7. `python part_c_segments.py`
8. `python part_d1_client_demo.py`
9. `python part_d2_classify.py`
10. `python part_d3_extract.py`
11. `python part_d4_rag_eval.py` (first run downloads the ~90 MB embedding model once)
12. `python copilot.py`

Every number in this README is printed by one of these scripts; the output of our run is saved in `logs/part_a.txt` … `logs/part_d5.txt`.

## Part A

### A1 Set-up
Virtual environment, `requirements.txt`, `.gitignore` (lists `.env`, `.venv/`, `venv/`, `__pycache__/`). `python generate_data.py` printed exactly `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`.

### A2 Audit of the raw tables

**subscribers.csv** — shape (2,415, 17)

| column | dtype | missing | missing % |
|---|---|---|---|
| subscriber_id | str | 0 | 0.00 |
| city | str | 0 | 0.00 |
| plan_id | str | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | str | 116 | 4.80 |
| auto_renew | str | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | str | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

**recharges.csv** — shape (13,055, 6); all six columns (recharge_id, subscriber_id, recharge_date, amount_inr, status, channel) are read as text and have 0 missing values (0.00%). `amount_inr` is text because some values arrive as `INR 498`.

| Check | subscribers | | Check | recharges |
|---|---|---|---|---|
| rows | 2,415 | | rows | 13,055 |
| exact duplicate rows | 15 | | exact duplicate rows | 60 |
| distinct subscriber_id | 2,400 | | distinct recharge_id | 12,995 |
| blank age | 99 | | amount_inr not a plain number | 366 |
| age outside 10–100 | 6 | | raw status spellings | 6 |
| blank payment_mode | 116 | | rows with unknown subscriber_id | 10 |
| raw city spellings | 22 | | | |
| raw auto_renew spellings | 6 | | | |
| blank next_cycle_recharge_inr | 516 | | | |

### A3–A4 Cleaning rules and what each changed

| Table | Rule | Values / rows changed |
|---|---|---|
| subscribers | drop exact duplicate rows | 15 rows removed → 2,400 rows |
| subscribers | city: trim, ignore case, map Bangalore→Bengaluru, Bombay→Mumbai, Madras→Chennai, Calcutta→Kolkata, New Delhi→Delhi, Hyd→Hyderabad | 892 values changed; 22 spellings → 7 cities |
| subscribers | auto_renew: yes/Y/Yes → Yes, no/N/No → No | 695 values changed; 6 spellings → 2 |
| subscribers | age outside 10–100 → missing | 6 values |
| recharges | drop exact duplicate rows | 60 rows removed |
| recharges | drop rows whose subscriber is not in subscribers | 10 rows removed → 12,985 rows |
| recharges | lower-case status | 5,099 values re-cased; 6 spellings → 3 |
| recharges | amount_inr to number; text such as `INR 498` rebuilt as that subscriber's monthly_recharge_inr | 364 values rebuilt |
| recharges | parse recharge_date as a date (`%Y-%m-%d`) | 12,985 values parsed, none failed |
| plans | copied unchanged | 0 |

**Clean subscribers:** Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156; auto_renew No 1,355 / Yes 1,045; 104 missing age (blank or impossible, counted after de-duplication) and 114 missing payment_mode remain; 514 churned (21.42%).

**Clean recharges:** 12,985 rows; status success 11,442, failed 1,422, pending 121; total successful recharge amount INR 6,457,573.

**No missing value was filled in Part A.** Imputing here would compute medians or modes over all 2,400 subscribers, including those that later become the test set, so test rows would influence the model. Imputation therefore happens inside the Part B pipeline, fitted on training rows only. The blank `next_cycle_recharge_inr` values are meaningful (the subscriber left) and must stay blank.

### A5 SQLite and queries
The three clean tables are written to `data/tataplay.db` (tables `subscribers`, `recharges`, `plans`) with `DataFrame.to_sql`. The four queries live in `sql/queries.sql` and are run from `part_a_data.py`. Only successful recharges are used.

**Q1 — revenue by plan**

| plan_name | revenue (INR) | average recharge (INR) | distinct subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

pandas `groupby` check for Premium: revenue 1,471,199, mean 860.35, 339 subscribers — identical (asserted in code).

**Q2 — never successfully recharged:** 76 subscribers, 68 of them with `tenure_months = 0`. An INNER JOIN keeps only subscribers that have at least one matching successful recharge row, so these 76 would simply vanish from the result without any error or warning. A LEFT JOIN keeps every subscriber and fills the recharge columns with NULL, which is exactly what lets us find them with `IS NULL`.

**Q3 — ranking within a city**

| city | subscribers with RANK() = 1 | ROW_NUMBER() = 1 |
|---|---|---|
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

Kolkata, first four rows:

| subscriber_id | total (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---|---|---|---|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "the top spender per city" use `RANK() = 1`: it returns every subscriber tied for the top total (Kolkata: TP00074 and TP00917), whereas `ROW_NUMBER() = 1` silently keeps just one of them by an arbitrary tie-breaker, and `DENSE_RANK()` only matches here by accident — it does not skip places after a tie, so as soon as the list becomes "top 3" it returns subscribers from more than three positions (TP00143 is ranked 2nd although two people spent more).

**Q4 — running total for TP00010**

| recharge_id | date | amount | running total |
|---|---|---|---|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

5 rows; the running total ends at INR 2,490.

## Part B

### B1 Framing

| Question | Answer |
|---|---|
| What decision does the prediction drive? | Whether to make a retention offer to a subscriber before the April 2026 cycle. |
| Who acts, and what do they do differently? | The retention desk: it calls flagged subscribers with an offer from the retention policy, and leaves the rest alone. |
| Exact target column | `churned` (1 = cancelled in April 2026). |
| Number, category or absent? | A category (binary classification). |
| What does a wrong prediction cost? | Missing a subscriber who then leaves (false negative): INR 1,200 lost revenue. Offering a deal to a subscriber who would have stayed (false positive): INR 300. A miss is 4× as costly as a needless offer. |

Class balance: 514 churners of 2,400 (21.42%).

### B2 Modelling table, split and leakage
**(a)** Three recharge features as of 2026-03-31 are joined to each subscriber (`features.build_features`): `n_success_6m`, `n_failed_6m` (0 when there are no rows) and `recency_days` (days from 2026-03-31 to the last successful recharge; missing for 76 subscribers). Features: 12 numeric (tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m, recency_days) and 4 categorical (city, plan_id, payment_mode, auto_renew).

**(b) Split**

| set | rows | churners | purpose |
|---|---|---|---|
| train | 1,440 | 308 | fit the preprocessing and every model (incl. cross-validation) |
| validation | 480 | 103 | compare models, pick the alert threshold, pick the final model |
| test | 480 | 103 | one final, untouched estimate of real-world performance — used once, after every choice is fixed |

**(c) Leakage.** By the data dictionary, `closure_request_logged` is recorded while the subscriber is already leaving (in the label window) and `next_cycle_recharge_inr` is known only after the next cycle — neither exists on 2026-03-31, so neither may be a feature.

| Random forest (100 trees), validation set | accuracy | churn-class F1 |
|---|---|---|
| with the two leaky columns | 0.983 | 0.961 |
| without them | 0.823 | 0.509 |

The leaky model is "predicting" churn from the traces of churn itself (a logged closure request, a blank next recharge), information that only appears after the subscriber has decided to leave. At prediction time on 31 March those columns do not exist, so the 0.98 would collapse in production; the honest model is the one without them.

### B3 Preprocessing
One `ColumnTransformer`: numeric → `SimpleImputer(median)` → `StandardScaler`; categorical → `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore")`. Fitted on the 1,440 training rows only and placed inside every model's `Pipeline`.

| item | value |
|---|---|
| output columns | 31 |
| median age learned by the imputer | 38.0 |
| mean tenure_months learned by the scaler (train) | 22.65 |
| mean tenure_months, all 2,400 subscribers | 22.46 |
| missing values after transform (train, validation, test) | 0 (asserted) |

The two means differ because the scaler only saw the 1,440 training rows; that is intended, since letting it see validation or test rows would leak their information into the model.

### B4 Baseline, simple models and overfitting (validation set)

| model | accuracy | precision | recall | churn F1 | train accuracy |
|---|---|---|---|---|---|
| majority class ("always stays") | 0.785 | 0.000 | 0.000 | 0.000 | – |
| LogisticRegression(max_iter=1000) | 0.833 | 0.646 | 0.495 | 0.560 | – |
| DecisionTree (unrestricted) | – | – | – | 0.459 | 1.000 |
| RandomForest (100 trees, default) | 0.823 | – | – | 0.509 | 1.000 |

Decision-tree depth sweep:

| max_depth | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| train accuracy | 0.815 | 0.832 | 0.839 | 0.844 | 0.863 | 0.883 | 0.908 | 0.924 | 0.944 | 0.957 |
| validation F1 | 0.434 | 0.413 | 0.408 | 0.422 | 0.529 | **0.545** | 0.502 | 0.489 | 0.461 | 0.440 |

Best validation F1 at depth 6. Past depth 6 training accuracy keeps rising while validation F1 falls, so the extra depth is memorising noise in the 1,440 training rows rather than learning patterns that carry over. A greedy tree always takes the split that best purifies the current node, and with no depth limit it keeps splitting until each leaf is pure, which ends with leaves of one or two subscribers that encode coincidences.

### B5 Tuning with cross-validation (training rows only)
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `GridSearchCV(scoring="f1")`.

| model | grid | combinations | fits | best parameters | CV F1 mean | CV F1 std |
|---|---|---|---|---|---|---|
| logistic regression | C ∈ {0.01, 0.1, 1, 10, 100} | 5 | 25 | C = 100 | 0.507 | 0.035 |
| random forest | n_estimators {50,100,150} × max_depth {3,4,5,6,8} × max_features {3,4,5} | 45 | 225 | max_depth 8, max_features 5, n_estimators 100 | 0.434 | 0.060 |

Logistic regression by C: 0.01 → 0.415, 0.1 → 0.500, 1 → 0.503, 10 → 0.505, 100 → 0.507 (every C ≥ 0.1 is within 0.01 of the best). Logistic regression is the more consistent model (fold-to-fold std 0.035 vs 0.060). That matters because a model whose score swings a lot between folds may do much worse than its average on next month's subscribers; a steady score is a more trustworthy promise to the retention desk.

### B6 Cost-based threshold (validation), then the test set once
Cost = 1,200 × missed churners + 300 × needless offers.

Validation cost by threshold (INR):

| threshold | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.35 | 0.40 | 0.45 | 0.50 | 0.60 | 0.70 | 0.80 | 0.90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random forest | 75,000 | 63,900 | 55,800 | 56,400 | **51,900** | 57,300 | 57,900 | 66,000 | 75,600 | 102,000 | 109,200 | 122,400 | 123,600 |
| logistic regression | 65,400 | 61,200 | **56,400** | 60,600 | 61,500 | 62,400 | 63,900 | 66,600 | 72,300 | 79,500 | 85,800 | 91,800 | 109,200 |

Cheapest threshold: random forest 0.30 (INR 51,900); logistic regression 0.20 (INR 56,400). Both are far below 0.5 because a missed churner costs four times a needless offer.

**Test set (used once, after the thresholds and model were fixed):**

| policy / model | TN | FP | FN | TP | precision | recall | F1 | cost (INR) | % of no-action |
|---|---|---|---|---|---|---|---|---|---|
| no action | – | – | – | – | – | – | – | 123,600 | 100% |
| offer everybody | – | – | – | – | – | – | – | 113,100 | 91.5% |
| **random forest @ 0.30 (selected)** | 311 | 66 | 29 | 74 | 0.529 | 0.718 | 0.609 | **54,600** | 44.2% |
| logistic regression @ 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 | 41.3% |

**Selected model: the tuned random forest**, because it had the lower validation cost (INR 51,900 vs 56,400); the selection was made before looking at the test set, and the test result is not used to overturn it, even though logistic regression happens to be a little cheaper on the test set — the two are within one validation-curve wobble of each other. The forest is harder to explain than logistic regression, which has one signed weight per feature, but its drivers are easy to tell the retention desk in plain words (support calls, how long since the last successful recharge, tenure — see B7), and it raises fewer needless offers (66 vs 102), which keeps the desk's call list shorter. If the desk later needs a fully transparent rule, the logistic model is a close and defensible fall-back. On the test set the selected model meets all three bars: cost INR 54,600 ≤ 74,160 (60% of no-action), recall 0.718 ≥ 0.55, F1 0.609 ≥ 0.50.

### B7 Explain, persist and score
**(a) Random forest — top 5 importances**

| feature | importance | business reading |
|---|---|---|
| num__support_calls_90d | 0.198 | Frequent support calls are the strongest warning sign of an unhappy subscriber. |
| num__recency_days | 0.090 | A long gap since the last successful recharge means the subscriber is already drifting away. |
| num__tenure_months | 0.082 | New subscribers leave far more often than long-standing ones. |
| num__n_success_6m | 0.079 | Fewer successful recharges in six months = weaker habit of paying. |
| num__hd_hours_per_week | 0.067 | Heavier viewing (here HD hours) signals engagement and lower risk. |

**Logistic regression — coefficient signs (standardised features)**

| feature | coefficient | business reading |
|---|---|---|
| support_calls_90d | +1.075 | More support calls → higher churn odds. |
| recency_days | +0.273 | Longer since the last successful recharge → higher risk. |
| n_failed_6m | +0.211 | Failed recharges push subscribers out (payment friction). |
| tenure_months | −0.511 | Longer tenure → lower churn odds. |
| monthly_recharge_inr | −0.223 | Subscribers on bigger packs are slightly less likely to leave. |
| n_success_6m | −0.218 | A steady record of successful recharges → lower risk. |

**(b)** The selected pipeline (preprocessing + tuned random forest) is saved with `joblib.dump` to `outputs/churn_model.joblib`, reloaded with `joblib.load`, and reproduces the original test probabilities and threshold predictions exactly (`True`, checked with `np.array_equal`). The threshold (0.30) is stored next to it in `outputs/churn_model_meta.json`.

**(c)** `outputs/test_scores.csv`: 480 rows, columns `subscriber_id, churn_probability, churned`.

**(d) No imputer, scaler, encoder or threshold search saw test rows.** Order of use:
1. Split once into train / validation / test (stratified, random_state 42).
2. **Train** (1,440): fit the ColumnTransformer and all models; 5-fold grid search runs inside these rows only.
3. **Validation** (480): leakage experiment, baselines, depth sweep, cost curve and threshold, model selection.
4. **Test** (480): touched once at the end to report the final confusion matrix and cost, then scored for `test_scores.csv`.

## Part C

### C1 K-means (tenure_months, hours_watched_per_week, monthly_recharge_inr; standardised; n_init 10, random_state 42)

| K | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| inertia | 3728.2 | 2813.0 | 2193.9 | 1781.1 | 1502.5 | 1292.8 | 1191.4 |
| silhouette | 0.420 | 0.346 | 0.340 | 0.343 | 0.344 | 0.364 | 0.336 |

The elbow is soft: inertia drops by ~915 from K=2→3 and ~620 from 3→4, then the gains shrink (~410, ~280, ~210). Silhouette is almost flat from 3 to 6 (0.340–0.346). **Chosen K = 4**: it sits at the end of the steep part of the curve, its silhouette is as good as K=3 or 5, and its four groups map cleanly to four retention treatments (new subscribers, budget light viewers, loyal mid-tier, premium).

Inertia is the total squared distance to the nearest centroid, and adding centroids can only shorten those distances, so K=8 always beats K=2 on inertia. K=2 has the best silhouette because the data splits most cleanly into two big blobs (roughly low-spend and high-spend), which is well separated but too coarse to act on. Neither number alone chooses K: inertia always prefers more clusters and silhouette often prefers the fewest, so we combine the elbow, the silhouette and whether the segments mean something to the business.

### C2 Profile, names and assignment (K = 4)

| segment_id | name | size | mean tenure (months) | mean hours / week | mean monthly recharge (INR) | churn rate | recommended action |
|---|---|---|---|---|---|---|---|
| 3 | **At-Risk** (new joiners) | 784 | 6.3 | 14.9 | 513.5 | 32.8% | Onboarding care in the first months: auto-renew set-up, plan-fit call, early retention offers. |
| 0 | Budget Light Viewers | 593 | 23.6 | 7.1 | 301.3 | 22.4% | Keep costs low: cheap add-ons, UPI auto-renew nudges; avoid costly offers. |
| 1 | Loyal Heavy Viewers | 543 | 34.2 | 22.2 | 559.7 | 13.4% | Reward loyalty (add-on trials, renewal reminders); upsell to HD. |
| 2 | **Premium** | 480 | 34.2 | 33.6 | 942.3 | 10.6% | Protect with priority service and HD/sports upsell; avoid discounting. |

Premium = highest mean monthly recharge; At-Risk = highest churn rate. The churn label was used only to describe the segments, never to build them. Cluster numbers (0–3) are only labels with no order; they can change if the data or library version changes.

**New subscriber by hand** (tenure 4, 15 h/week, INR 520): scaled with the fitted scaler → (−1.206, −0.323, −0.143). Euclidean distance to each centroid: At-Risk 0.153, Budget Light Viewers 1.708, Loyal Heavy Viewers 2.094, Premium 3.117. Nearest = At-Risk (segment 3); `kmeans.predict` also returns 3 — they agree.

`outputs/segments.csv`: 2,400 rows, columns `subscriber_id, segment_id, segment_name`.

### C3 Collinearity and the spend model
**(a) Correlation of the viewing columns**

| | hours | HD hours | sports hours | channels |
|---|---|---|---|---|
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs above |0.9|: hours–HD 0.979, hours–sports 0.947, hours–channels 0.938, HD–sports 0.927, HD–channels 0.921 (sports–channels 0.891 is just below).

**(b) Predicting next_cycle_recharge_inr for stayers** (churned = 0; 7 features; 1,508 train / 378 test rows; StandardScaler → model; alpha by 5-fold `GridSearchCV(scoring="r2")`)

| model | best alpha | CV R² | test R² | test MAE (INR) | test RMSE (INR) |
|---|---|---|---|---|---|
| LinearRegression | – | 0.9941 | 0.993 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.993 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.993 | 20.11 | 24.65 |

**(c) Lasso zero coefficients:** `tenure_months`, `hours_watched_per_week`, `channels_watched`. Lasso's penalty makes it cheaper to carry information in one coefficient than to split it across several, so when two features say nearly the same thing it keeps the one that explains the target slightly better (here HD and sports hours) and pushes the redundant one to exactly zero. `hours_watched_per_week` is 0.98 correlated with HD hours, so it adds almost nothing once HD hours is in the model, and tenure has no real link to next month's spend.

**(d) Stability of the hours_watched_per_week coefficient** (five 80% subsamples, `random_state` 0–4):

| model | coefficients across the five fits | std (ddof=0, used) | std (ddof=1) |
|---|---|---|---|
| LinearRegression | −5.73, −1.71, −4.84, −7.74, −4.73 | **1.945** | 2.175 |
| Ridge(alpha=30) | 13.26, 15.55, 13.58, 13.02, 13.79 | **0.896** | 1.001 |

With strongly correlated features, ordinary least squares can trade weight between the twins almost freely, so a single coefficient jumps around (and even has a counter-intuitive negative sign) when the sample changes slightly; Ridge shrinks the weights and shares them across the correlated group, halving the spread. Individual coefficients of correlated features should therefore not be read as "the effect of hours watched"; predictions are reliable, single coefficients are not.

### C4 Revenue at risk
For the 480 test subscribers: `predicted_next_recharge_inr` from the best Ridge pipeline (alpha 0.01), `revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr`. Top 15 written to `outputs/retention_priority.csv`:

| subscriber_id | churn prob. | predicted next recharge | revenue at risk | segment | churned |
|---|---|---|---|---|---|
| TP00798 | 0.828 | 973.55 | 805.91 | Premium | 1 |
| TP02346 | 0.729 | 1,012.06 | 737.67 | Premium | 1 |
| TP02228 | 0.585 | 1,194.10 | 698.21 | Premium | 1 |
| TP00923 | 0.525 | 1,298.76 | 681.43 | Premium | 1 |
| TP00986 | 0.704 | 908.66 | 639.42 | At-Risk | 1 |
| TP00061 | 0.685 | 866.39 | 593.16 | At-Risk | 1 |
| TP00453 | 0.570 | 1,037.07 | 590.93 | At-Risk | 1 |
| TP01620 | 0.648 | 893.39 | 578.53 | At-Risk | 1 |
| TP00188 | 0.647 | 784.09 | 507.38 | Loyal Heavy Viewers | 1 |
| TP01548 | 0.367 | 1,320.75 | 484.83 | Premium | 0 |
| TP02317 | 0.432 | 1,116.04 | 482.49 | Premium | 1 |
| TP01015 | 0.398 | 1,195.13 | 476.12 | Premium | 0 |
| TP00834 | 0.653 | 726.82 | 474.83 | At-Risk | 1 |
| TP02113 | 0.757 | 621.59 | 470.50 | Loyal Heavy Viewers | 1 |
| TP00789 | 0.438 | 1,069.05 | 468.49 | Premium | 0 |

Sum of revenue at risk for the 15: **INR 8,689.90**; **12 of the 15 actually churned** (80%, vs a 21% base rate). This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.

## Part D

### D1 A reliable client (`llm_client.py`)
`call_llm(messages, temperature=0.0, max_tokens=300)` builds the `Authorization: Bearer …` and `Content-Type` headers and the payload (model `openai/gpt-4o-mini`), posts to `mock_llm.URL` via `mock_llm.post`, returns the text only on 200, retries only on 429 (max 3 retries, waiting `BASE_DELAY × 2**n` with `BASE_DELAY = 0.05`), raises `LLMError` immediately for 400/401/404, and warns and counts when `finish_reason == "length"`. `LLM_MODE=live` switches the same function to `requests.post` against the real endpoint with the key from `OPENROUTER_API_KEY` (see Overview). Demonstrations (`part_d1_client_demo.py`, `mock_llm.reset()` before each):

| demo | result |
|---|---|
| (a) no Authorization header | 401 `Missing or invalid Authorization header` (no retry) |
| (a) wrong URL | 404 `Not Found` (no retry) |
| (b) `max_tokens=3` | `finish_reason = "length"`, text `"I am"`, warning raised |
| (c) "What is my name?" alone | `I do not know your name.` |
| (c) with "My name is Asha." + an assistant reply in the same list | `Your name is Asha.` — the model has no memory; history must be resent |
| (d) 30 calls after a reset | 3 rate-limited responses recovered, 33 calls to `post` in total |

### D2 Prompt design and few-shot classification
Chain: `ChatPromptTemplate.from_messages([...]) | chat_step | StrOutputParser()`, where `chat_step` is a plain function that turns the prompt value's messages (`.type`, `.content`) into role dicts and calls `call_llm`. 146 readable tickets (the four `...` tickets dropped).

| prompt | valid labels | correct | accuracy | rate limits recovered |
|---|---|---|---|---|
| weak (`TICKET CLASSIFIER. Classify the ticket.`) | 0 / 146 | 0 | 0.00% | 18 |
| strong zero-shot (role, task, 4 labels, "only the label", no new labels) | 146 / 146 | 123 | 84.25% | 18 |
| few-shot (strong + 13 `Ticket:`/`Label:` examples) | 146 / 146 | 142 | **97.26%** | 18 |

The weak prompt returns a sentence ("This looks like a cancellation ticket because…"), never a bare label. Results: `outputs/ticket_classification.csv`.

Tickets the few-shot prompt still gets wrong:

| ticket | true | predicted | text |
|---|---|---|---|
| T0041 | plan_change | billing | "My last recharge went through fine, now I want to move to the Premium plan." |
| T0094 | cancellation | signal | "I want to cancel my subscription because the picture keeps freezing." |
| T0110 | signal | cancellation | "I do not want to cancel, but there is no signal since last night." |
| T0136 | signal | cancellation | same as T0110 + "Please help." |

All four mention two intents — a word from one category used only as context ("recharge went through fine", "do not want to cancel") next to the real request. To fix them, add few-shot examples of exactly these mixed tickets (including negated mentions such as "do not want to cancel") and tell the model to label the customer's main request, not every topic mentioned; for a real model, a short "first state the main request, then the label" step would also help. Chain-of-thought prompting is worth its extra tokens when the label needs multi-step reasoning (weighing several intents, applying policy conditions); here 97% of tickets have one clear intent and a single label word is enough, so paying for reasoning text on every ticket would mostly be wasted.

### D3 Validated extraction with retry and graceful failure
`TicketRecord`: `subscriber_id: Optional[str]`, `category: Literal[billing, signal, plan_change, cancellation, other]`, `urgency: int = Field(ge=1, le=5)`, `wants_refund: bool`.

Pydantic on hand-made inputs:

| input | result |
|---|---|
| urgency = "3" (string) | converted to the integer 3 |
| urgency = 9 | `ValidationError`, field `urgency`, type `less_than_equal` |
| category = "refund" | `ValidationError`, field `category`, type `literal_error` |

Chain: system message starting `TICKET EXTRACTOR` with `parser.get_format_instructions()` inserted via `.partial(...)`, human message = the ticket text only, then the function, then `PydanticOutputParser(TicketRecord)`. On an `OutputParserException` the bad reply is appended as an assistant message plus a user message `VALIDATION ERROR: <error>` and the call is retried (max 2 retries); a ticket that still fails is recorded as `manual_review` and the run continues.

| outcome (150 tickets) | count |
|---|---|
| valid on the first attempt | 118 |
| valid after one retry | 28 |
| manual_review (the four `...` tickets: T0018, T0059, T0104, T0141) | 4 |

| first-attempt failure kind | count |
|---|---|
| not valid JSON — chatty prose wrapping a single-quoted dict | 12 |
| not valid JSON — "I am unable to extract anything" (unreadable ticket) | 4 |
| valid JSON breaking the schema — urgency 7 | 6 |
| valid JSON breaking the schema — category outside the list ("Billing Issue") | 10 |
| **total** | **32** |

23 rate-limited responses were recovered. Among the 146 valid records, 31 have `wants_refund = true` and 75 have a null `subscriber_id`. Output: `outputs/ticket_extractions.jsonl` (ticket_id, status, attempts, record or null). In production, `manual_review` tickets would go to a human queue with the original text and the failed replies attached, would not trigger any automatic action, and their count would be monitored; a spike signals a prompt, model or input-channel problem.

### D4 Retrieval-augmented policy assistant (`rag.py`, `part_d4_rag_eval.py`)
**(a) Chunking** `chunk_text(text, 400, 60)`: starts at 0, 340, 680…, used only while `start + overlap < len(text)`. 13 chunks: cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2.

**(b) Store:** in-memory `chromadb.Client()`, collection with cosine space, `SentenceTransformerEmbeddingFunction("all-MiniLM-L6-v2")`, ids `<file>::<n>`, metadata `{source, chunk}`. `retrieve(query, k=3)` returns source, similarity (= 1 − cosine distance) and text.

**(c) Retrieval on the 16 evaluation questions**

| measure | result |
|---|---|
| answerable questions with the correct file in the top 3 | 12 / 12 |
| answerable questions with the correct top-1 file | 12 / 12 |
| top-1 similarity, 12 answerable | 0.334 to 0.637 (mean ≈ 0.51) |
| top-1 similarity, 4 unanswerable (cricket, paneer recipe, student discount, roaming) | 0.069, −0.047, 0.295, 0.304 |
| keyword baseline (shared non-stop words, ties alphabetical), top-1 correct | 9 / 12 |

Meaning-based search matches questions to policy sentences even when they share no words ("top-up money was deducted" vs "amount is debited", "likely to leave" vs "High risk", "extra channel packs" vs "add-on packs"), while the keyword baseline only counts literal overlaps and is fooled by common words such as "plan" or "payment". The unanswerable question closest to being mistaken for an answerable one is "Is international roaming available on the mobile app?" (0.304), followed by "Does the company offer a student discount?" (0.295): both use real policy vocabulary ("app", "discount", "offer") that appears in the technical-support and retention policies, even though no policy answers them.

**(d) Threshold and grounding.** Rejection threshold **0.32** (computed midpoint 0.319), midway between the lowest answerable (0.334) and the highest unanswerable (0.304) top-1 similarity. The margin is thin: the window is only about 0.03 wide, so a different embedding build could move a borderline question across it. `answer(question)` returns exactly `I don't have enough information to answer that.` below the threshold without calling the model; otherwise it sends a `POLICY ASSISTANT` system message telling the model to answer using only the context, and a user message `CONTEXT:` / `[file]` chunks / `QUESTION:` / question.

| measure (`outputs/rag_eval.csv`) | grounded | ungrounded (`POLICY ASSISTANT. Answer the question.`, no threshold) |
|---|---|---|
| answerable answers containing the expected fact | 12 / 12 | 0 / 12 |
| unanswerable questions answered with the fallback sentence | 4 / 4 | 0 / 4 |
| distinct answers | – | 1: "As of my last update, this is usually processed within 3 working days and the fee is typically INR 500." for every question |

Without grounding the model invents one confident, wrong answer for every question.

**(e) Chunk size.** Rebuilt with size 200, overlap 30:

| chunking | chunks | expected fact in top-3 chunks | grounded answers containing the fact |
|---|---|---|---|
| 400 / 60 | 13 | 12 / 12 | 12 / 12 |
| 200 / 30 | 25 | 11 / 12 | 8 / 12 |

Smaller chunks cut policy sentences in half, so the part of a sentence that matches the question and the part that holds the fact (the number or time limit) often land in different chunks; retrieval then returns the matching half and the model answers from a fragment without the fact. Each small chunk also carries less surrounding context, which makes its embedding less distinctive.

### D5 The Retention Copilot (`copilot.py`)
`build_brief(subscriber_id)` for each of the 15 priority subscribers: (i) reads `tenure_months` and the failed-recharge count from `data/tataplay.db` with SQL (NULL sum → 0) and rebuilds the full feature row with the shared `features.build_features` (None → NaN); (ii) takes `churn_probability` from `retention_priority.csv`, re-scores with `outputs/churn_model.joblib` and asserts both agree to 4 decimals (all 15 do), then sets `risk_band` (High ≥ 0.40, Medium ≥ 0.20, else Low); (iii) reads the segment from `outputs/segments.csv`; (iv) retrieves the top 3 chunks for `retention offer for a {band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges`; (v) calls the model with a `RETENTION BRIEF` system message (one JSON object only, use only the policy context) and the `FACTS:` / `POLICY CONTEXT:` user message (integers cast with `int`); (vi) validates with the Pydantic model `RetentionBrief` using the same parse-and-retry loop as D3, plus consistency checks (same subscriber_id and risk_band as sent, policy_source is a real policy file). Output: `outputs/retention_briefs.jsonl`.

| measure | result |
|---|---|
| valid and consistent briefs | 15 / 15 |
| risk band | High 13, Medium 2 |
| auto-renew setup call + 7-day grace extension | 4 |
| loyalty discount of 15 percent | 4 |
| free add-on pack for 2 months | 5 |
| "No retention offer applies" | 2 |
| policy_source | retention_offers_policy.txt for all 15 |
| briefs that follow the rule below | 15 / 15 |

TP01015 has a churn probability of 0.3984, just below the 0.40 cut-off, so it is Medium; this run reproduces the brief's reference counts (13 High / 2 Medium; 4 / 4 / 5 / 2), and the counts agree with our own probabilities and the rule. TP01548 (0.3671) is the other Medium subscriber.

| condition (from retention_offers_policy.txt) | action | subscribers here |
|---|---|---|
| High and failed recharges in 6 months ≥ 3 | auto-renew setup call + 7-day grace extension | TP00798, TP02346, TP00188, TP02113 |
| otherwise High and tenure ≥ 12 months | loyalty discount of 15 percent on the next three recharges | TP02228, TP00923, TP02317, TP00789 |
| otherwise High | free add-on pack for 2 months | TP00986, TP00061, TP00453, TP01620, TP00834 |
| Medium or Low | no retention offer | TP01548, TP01015 |

## Limitations and Next Steps

1. **Synthetic data.** Every table comes from `generate_data.py`; real subscriber behaviour is noisier and the relationships (e.g. viewing hours almost perfectly predicting next spend, R² 0.993) are far cleaner than reality. Next: retrain and re-validate on real exports.
2. **A single time window.** The model learns from one six-month window and one label month (April 2026). Seasonality, price changes and drift are untested. Next: an out-of-time validation (train on earlier months, test on later ones) and monthly monitoring of calibration and cost.
3. **A deterministic mock instead of a real model.** The classifier, extractor, policy assistant and brief writer are scored against `mock_llm.py`, whose behaviour is rule-based. A real model will make different, less predictable errors. Next: run the same evaluation sets in `LLM_MODE=live` and add regression tests on the outputs.
4. **Test-set-based priority list.** The revenue-at-risk list ranks test subscribers whose outcome is already known; it shows the method, not live performance. Next: score the current month's active base and measure retention uplift with a hold-out (control) group.
5. **Thin retrieval-threshold margin.** The gap between the weakest answerable and strongest unanswerable similarity is only about 0.03, on just 16 questions. Next: a larger labelled question set, sentence-aware chunking, and a re-ranker or second check before refusing.
6. **Costs and offers are simplified.** INR 1,200 / 300 are flat assumptions; the offers themselves cost different amounts and not every contacted churner is saved. Next: plug offer cost and acceptance rates into the threshold choice.
7. **Model choice is close.** Random forest and logistic regression are within a few thousand rupees of each other on both validation and test; with more data the simpler, more explainable logistic model may be preferable.
