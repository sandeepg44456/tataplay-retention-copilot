# Tata Play Subscriber Retention & Support Copilot

## Overview
An internal tool built in four connected parts: a trusted SQLite database (Part A), a churn model (Part B), customer segments with a revenue-at-risk list (Part C), and a language-model support copilot with ticket classification, validated extraction, a grounded policy assistant and retention briefs (Part D). All data is synthetic and fictional. All model calls go through the offline `mock_llm.py`. Money is in INR.

The two supplied files `generate_data.py` and `mock_llm.py` are unmodified.

Versions used: Python 3.11.5, pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, joblib 1.6.0, onnxruntime 1.20.1.

Embeddings: Chroma's built-in `ONNXMiniLM_L6_V2` (the same all-MiniLM-L6-v2 model). PyTorch would not load on my Windows machine, and newer onnxruntime builds crashed on import, so onnxruntime is pinned to 1.20.1. `sentence-transformers` and `torch` appear in `requirements.txt` because of `pip freeze`, but no script uses them.

## Reproduce
Run from the repository root, one command at a time.

1. `python -m venv .venv`
2. Activate it: `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate` (Mac/Linux)
3. `pip install -r requirements.txt`
4. `python generate_data.py` (last line must be `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`)
5. `python part_a.py`
6. `python part_b.py`
7. `python part_c.py`
8. `python part_d1_client_demo.py`
9. `python part_d2_classifier.py`
10. `python part_d3_extraction.py`
11. `python part_d4_rag.py` (downloads the ONNX model, about 80 MB, on first run)
12. `python copilot.py`

| Script | Writes |
|---|---|
| `part_a.py` (+ `sql/queries.sql`) | `data/clean/*.csv`, `data/tataplay.db` |
| `features.py` | shared feature builder, imported by `part_b.py` and `copilot.py` |
| `part_b.py` | `outputs/churn_model.joblib`, `outputs/test_scores.csv`, `outputs/model_choice.json` |
| `part_c.py` | `outputs/segments.csv`, `outputs/retention_priority.csv` |
| `llm_client.py`, `part_d1_client_demo.py` | the client and its four demonstrations |
| `part_d2_classifier.py` | `outputs/ticket_classification.csv` |
| `part_d3_extraction.py` | `outputs/ticket_extractions.jsonl` |
| `part_d4_rag.py` | `outputs/rag_eval.csv` |
| `copilot.py` | `outputs/retention_briefs.jsonl` |

Live mode: set the environment variable `LLM_MODE=live` and `LLM_API_KEY` (in the shell, or in a `.env` file listed in `.gitignore`). `call_llm` then uses `requests.post` against the real URL. The key is read only from the environment and is never in the code. No script makes a live call by default.

## Part A: Data Foundation
No missing value was filled in Part A. Imputation happens inside the Part B pipeline, after the split, so that no test row can influence an imputed value.

**Audit of the raw tables**

| Table | Figure | Value |
|---|---|---|
| subscribers | rows / exact duplicate rows / distinct subscriber_id | 2,415 / 15 / 2,400 |
| subscribers | blank age / age outside 10-100 / blank payment_mode | 99 / 6 / 116 |
| subscribers | raw city spellings / raw auto_renew spellings | 22 / 6 |
| subscribers | blank next_cycle_recharge_inr | 516 |
| recharges | rows / exact duplicate rows / distinct recharge_id | 13,055 / 60 / 12,995 |
| recharges | amount_inr not plain numbers / raw status spellings | 366 / 6 |
| recharges | rows whose subscriber_id is not in subscribers | 10 |

Shape, data types and per-column missing counts and percentages are printed by `part_a.py` (subscribers 2,415 x 17, recharges 13,055 x 6).

**Cleaning rules and how many rows or values each changed**

| Rule | Effect |
|---|---|
| Drop exact duplicate subscriber rows | 2,415 to 2,400 rows |
| Standardise city: trim, ignore case, map Bangalore, Bombay, Madras, Calcutta, New Delhi, Hyd | 7 cities: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156 |
| Map auto_renew to Yes / No | No 1,355, Yes 1,045 |
| Ages outside 10-100 set to missing | 6 values; 104 missing age and 114 missing payment_mode remain |
| Drop exact duplicate recharge rows | 13,055 to 12,995 rows |
| Drop recharges whose subscriber does not exist | 12,995 to 12,985 rows |
| Lower-case status | success 11,442, failed 1,422, pending 121 |
| Rebuild text amounts (such as "INR 498") from the subscriber's monthly_recharge_inr | 364 rebuilt (the raw audit counted 366; 2 of those sat in duplicate rows removed first) |
| Parse recharge_date as a date | all 12,985 rows |

Churned: 514 subscribers (21.42%). Total successful recharge amount: INR 6,457,573. `plans.csv` is copied unchanged.

**SQL results** (queries in `sql/queries.sql`, run from `part_a.py`)

| Q1 plan | Revenue | Average | Distinct subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

A pandas groupby on the Premium plan gives the same row (1,471,199 / 860.35 / 339).

- Q2: 76 subscribers never recharged successfully; 68 of them have tenure_months = 0.
- Q3: subscribers with RANK() = 1 per city: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4. ROW_NUMBER() = 1 is exactly one per city. Kolkata's first four rows: TP00074 (6,876; ranks 1/1/1), TP00917 (6,876; 1/1/2), TP00143 (6,582; 3/2/3), TP01355 (6,582; 3/2/4).
- Q4: subscriber TP00010 has 5 successful recharges; the running total ends at 2,490.

**Why an INNER JOIN would hide the 76 Q2 subscribers.** An INNER JOIN keeps only rows that have a match on both sides. These 76 subscribers have no successful recharge rows, so they vanish from the result, and a report built that way would look complete while silently leaving out subscribers who never paid.

**Top spender per city.** I would use ROW_NUMBER() with subscriber_id as the tie-break, because it returns exactly one row per city. RANK() and DENSE_RANK() give rank 1 to every tied subscriber, so the list is longer than one per city (for example Kolkata has two rank-1 subscribers, TP00074 and TP00917, tied at 6,876).

## Part B: Churn Prediction

**Framing**

| Question | Answer |
|---|---|
| Decision the prediction drives | Which subscribers get a retention offer before they cancel in April 2026 |
| Who acts and what changes | The retention desk contacts predicted churners instead of waiting for a closure request |
| Target column | `churned` |
| Target type | Category (binary: 1 cancelled, 0 stayed) |
| Cost of a wrong prediction | Missing a subscriber who leaves: INR 1,200. A needless offer to a subscriber who would stay: INR 300 |

Class balance: 514 of 2,400 churned (21.42%).

**Purpose of the three sets.** The training set is for fitting the preprocessing and the models. The validation set is for choosing the threshold and the model. The test set is used once, at the very end, to report the final result.

**Features and split.** Three recharge features are computed from the clean recharges as of 2026-03-31: n_success_6m, n_failed_6m and recency_days (missing for 76 subscribers; subscribers with no recharge rows get 0 for both counts). There are 12 numeric and 4 categorical features. The split is 80/20 first, then 75/25 of the rest, both with stratify and random_state=42: 1,440 train / 480 validation / 480 test rows, with 308 / 103 / 103 churners.

**Leakage.** `closure_request_logged` (recorded while the subscriber is leaving) and `next_cycle_recharge_inr` (known only after the next cycle) do not exist at prediction time. They are excluded from every real model and used only in this experiment (random forest, 100 trees, seed 42, validation set):

| Features | Accuracy | Churn F1 |
|---|---|---|
| With the two leaky columns | 0.983 | 0.961 |
| Without | 0.823 | 0.514 |

The leaky score is not a model I could ship. `closure_request_logged` is recorded while a subscriber is leaving, and `next_cycle_recharge_inr` is blank exactly when they leave, so both give away the answer. At prediction time neither exists, so the 0.961 F1 would fall to about 0.51 in real use.

**Preprocessing (fitted on training rows only).** One ColumnTransformer: numeric columns get a median imputer then StandardScaler; categorical columns get a most-frequent imputer then OneHotEncoder(handle_unknown="ignore"). Output columns: 31. Learned median age: 38.0. Scaler mean of tenure_months: 22.65, against a full-data mean of 22.46. Missing values after the transform: 0. The statistics differ because the scaler and imputer see only the 1,440 training rows, not all 2,400; this small difference is the price of keeping validation and test information out of preprocessing.

**Baseline and simple models (validation set)**

| Model | Result |
|---|---|
| Majority class ("stays") | accuracy 0.785, F1 0.000 |
| Logistic regression | accuracy 0.833, precision 0.646, recall 0.495, F1 0.560 |
| Decision tree, unrestricted | training accuracy 1.000, validation F1 0.459 |
| Random forest, default | training accuracy 1.000, validation F1 0.514 |

Decision-tree depth sweep:

| max_depth | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Training accuracy | 0.815 | 0.832 | 0.839 | 0.844 | 0.863 | 0.883 | 0.908 | 0.924 | 0.944 | 0.957 |
| Validation F1 | 0.434 | 0.413 | 0.408 | 0.422 | 0.529 | 0.545 | 0.488 | 0.489 | 0.468 | 0.440 |

Validation F1 is best at depth 6 (0.545). Training accuracy keeps climbing from 0.815 to 0.957 while validation F1 peaks and then falls to 0.440, so the tree is memorising noise in the training rows. A greedy tree picks the best split at each node with no view of later splits or of unseen data, so deep branches fit tiny groups of training rows that do not generalise.

**Cross-validated tuning** (training rows only; StratifiedKFold with 5 splits, shuffle, seed 42; scoring F1)

| Model | Combinations / fits | Best parameters | CV F1 mean (std) |
|---|---|---|---|
| Logistic regression | 5 / 25 | C = 100 | 0.507 (0.035) |
| Random forest | 45 / 225 | max_depth 8, max_features 5, n_estimators 100 | 0.439 (0.061) |

Logistic regression F1 by C: 0.01: 0.415, 0.1: 0.500, 1: 0.503, 10: 0.505, 100: 0.507.

Logistic regression is more consistent across folds (std 0.035 against 0.061). A smaller spread means the score depends less on which rows land in a fold, so the estimate of future performance is more trustworthy.

**Threshold chosen by cost** (validation set only; thresholds 0.10 to 0.90 in steps of 0.05; cost = 1,200 x missed churners + 300 x needless offers)

| Model | Cheapest threshold | Validation cost |
|---|---|---|
| Random forest | 0.30 | INR 53,100 |
| Logistic regression | 0.20 | INR 56,400 |

Both thresholds come from my own validation curves, not from the brief and not from the test set.

**Test set (used once, at the end)**

| Model | TN | FP | FN | TP | Precision | Recall | F1 | Cost |
|---|---|---|---|---|---|---|---|---|
| Random forest at 0.30 | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | INR 54,900 |
| Logistic regression at 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | INR 51,000 |

Reference policies on the test set: no action costs INR 123,600; offering everybody costs INR 113,100. The selected random forest costs INR 54,900, which is 44% of no action (bar: at most INR 74,160), with recall 0.718 (bar: at least 0.55) and F1 0.607 (bar: at least 0.50). All three bars are met.

**Model choice.** I selected the random forest because it had the lowest validation cost (INR 53,100 against 56,400) and it met all three test bars. Logistic regression happens to cost less on the test set, but I did not switch because of that, since the test set must not be used to choose a model. Logistic regression is easier to explain to the retention desk, because its coefficient signs read directly as "more calls, higher risk". The forest is harder to explain, but its feature importances still show the desk what drives risk. Because the validation gap is small, explainability is a real argument for logistic regression, and I would use its coefficients when explaining results to the desk.

**Explanation.** Five most important random-forest features: support_calls_90d 0.196, recency_days 0.091, tenure_months 0.082, n_success_6m 0.079, hd_hours_per_week 0.067. Logistic-regression coefficients (standardised features): support_calls_90d +1.075, tenure_months -0.511, n_failed_6m +0.211, recency_days +0.273.

- support_calls_90d (positive): subscribers who call often are frustrated, and frustration comes before leaving.
- tenure_months (negative): long-standing subscribers are more settled and loyal.
- n_failed_6m (positive): failed payments create friction and can end in a lapse.
- recency_days (positive): a long gap since the last successful recharge signals disengagement.

**Persistence.** The selected pipeline is saved to `outputs/churn_model.joblib`. Reloading it reproduces the original test probabilities and predictions exactly. `outputs/test_scores.csv` has 480 rows with subscriber_id, churn_probability, churned.

**No leakage into the test set.** No imputer, scaler, encoder or threshold search saw test rows. Order of use: the training rows were used to fit the preprocessing and all models, including the cross-validation inside the grid searches; the validation rows were used to choose the thresholds and the model; the test rows were used once, at the end, to report results.

## Part C: Segments, Spend Model and Revenue at Risk

**K-means** on tenure_months, hours_watched_per_week and monthly_recharge_inr (all 2,400 subscribers, standardised; n_init=10, seed 42):

| K | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| Inertia | 3728.2 | 2813.0 | 2193.9 | 1781.1 | 1502.5 | 1292.8 | 1191.4 |
| Silhouette | 0.420 | 0.346 | 0.340 | 0.343 | 0.344 | 0.364 | 0.336 |

Chosen K = 4. Inertia always falls as K grows, because more centroids put every point closer to one, so K=8 beats K=2 by construction. K=2 has the best silhouette (0.420) because two broad groups separate cleanly, but that is too coarse to act on. Neither fact picks K alone. I chose K=4 because the elbow bends there (the drops get smaller after 2,194), the silhouettes for K=3 to 6 are flat at about 0.34, and four segments gave clear, usable business profiles.

**Segment profile** (cluster numbers are only labels and have no order; the churn label describes segments but was never used to build them)

| Segment id | Name | Size | Mean tenure | Mean weekly hours | Mean monthly recharge | Churn rate | Recommended action |
|---|---|---|---|---|---|---|---|
| 0 | Budget Light Viewers | 593 | 23.58 | 7.08 | 301.33 | 0.22 | Offer low-price add-on or light-pack bundles to raise engagement and spend |
| 1 | Steady Families | 543 | 34.16 | 22.24 | 559.73 | 0.13 | Protect with loyalty perks and bundle reminders, since they are stable |
| 2 | Premium (highest mean recharge) | 480 | 34.20 | 33.64 | 942.32 | 0.11 | Priority support and proactive service checks, because losing one costs the most |
| 3 | At-Risk (highest churn) | 784 | 6.32 | 14.85 | 513.51 | 0.33 | Early outreach with auto-renew setup and a retention offer in the first months |

**Hand assignment** of a new subscriber (4 months tenure, 15 hours per week, INR 520 recharge): scaled with the fitted scaler, the Euclidean distances to the four centroids are 1.708, 2.094, 3.117 and 0.153. The nearest is segment 3 (At-Risk) at 0.153, and `kmeans.predict` agrees. `outputs/segments.csv` has 2,400 rows (subscriber_id, segment_id, segment_name).

**Collinearity.** Pairs with absolute correlation above 0.9: hours-HD 0.979, hours-sports 0.947, hours-channels 0.938, HD-sports 0.927, HD-channels 0.921 (sports-channels is 0.891, below the line).

**Spend model** (stayers only, churned = 0; 1,508 train / 378 test rows; StandardScaler then model; alpha chosen by 5-fold CV on R2)

| Model | Best alpha | CV R2 | Test R2 | MAE | RMSE |
|---|---|---|---|---|---|
| Linear regression | n/a | n/a | 0.9930 | 20.2 | 24.7 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.2 | 24.7 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.1 | 24.6 |

Lasso coefficients that are exactly zero: tenure_months, hours_watched_per_week, channels_watched. When several features carry nearly the same information, keeping one of them gives almost the same fit, and Lasso's L1 penalty rewards shrinking the others. A redundant feature adds almost nothing to accuracy, so its coefficient goes to exactly zero; here it dropped hours_watched_per_week, which is highly correlated with HD hours, sports hours and channels watched.

**Stability experiment.** Standard deviation of the hours_watched_per_week coefficient (on standardised data) across five random 80% subsamples of the training rows, using np.std with ddof=0: linear regression 1.95, Ridge with alpha 30 0.90. With ddof=1: 2.17 and 1.00. With correlated features the model can shift weight between them without changing its predictions, which is why test R2 is the same 0.993 for all three models. So an individual coefficient should not be read as the effect of one feature, even when the overall model is good.

**Revenue at risk.** For the 480 test subscribers, revenue_at_risk_inr = churn_probability x predicted next-cycle recharge from the Ridge pipeline. `outputs/retention_priority.csv` holds the 15 highest. Their revenue at risk sums to INR 8,716.53, and 12 of the 15 actually churned (bar: at least 9; base rate 21%). This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.

## Part D: Support Copilot

### 1. Reliable client (`llm_client.py`)
`call_llm(messages, temperature=0.0, max_tokens=300)` builds the headers and payload (model `openai/gpt-4o-mini`), calls `mock_llm.post` by default, returns text only on status 200, retries on 429 only (at most 3 retries, waiting 0.05 x 2**n seconds before retry n), raises an error without retrying on 400, 401 and 404, and prints a note when `finish_reason` is `length`. Every function has a docstring. With `LLM_MODE=live` it uses `requests.post` with the key from the environment.

| Demonstration (reset before each) | Result |
|---|---|
| No Authorization header | 401 |
| Wrong URL | 404 |
| `max_tokens=3` | finish_reason `length` |
| "What is my name?" alone | "I do not know your name." |
| Same question after "My name is Asha." and an assistant reply in the same list | "Your name is Asha." |
| 30 calls after a reset | 3 rate limits recovered, 33 calls to post |

### 2. Few-shot classification (146 readable tickets)
Built with `ChatPromptTemplate.from_messages`, the pipe operator and `StrOutputParser`.

| Prompt | Valid labels | Correct | Rate limits recovered |
|---|---|---|---|
| Weak | 0 of 146 | 0 | 18 |
| Strong zero-shot | 146 | 123 (84.25%) | 18 |
| Few-shot (13 examples) | 146 | 142 (97.26%) | 18 |

The four tickets few-shot still gets wrong:

| Ticket | True | Predicted |
|---|---|---|
| T0041 | plan_change | billing |
| T0094 | cancellation | signal |
| T0110 | signal | cancellation |
| T0136 | signal | cancellation |

Each of them mentions two intents. To fix them, I would add few-shot examples of mixed-intent tickets in which the real request wins over the passing mention, and I would tell the prompt to label the main action the customer asks for, not every topic they mention.

Chain-of-thought prompting is worth its extra tokens when a task needs several reasoning steps and writing them out improves accuracy, such as arithmetic or multi-condition decisions. Here the task is a single label choice that already reaches 97%, and the errors come from ambiguous tickets, not missing reasoning, so it is not needed.

### 3. Validated extraction (150 tickets)
Pydantic `TicketRecord` demonstrations: the string "3" for urgency becomes the integer 3; urgency=9 raises a ValidationError on field `urgency` (error type `less_than_equal`); category="refund" raises a ValidationError on field `category` (error type `literal_error`).

The chain is a TICKET EXTRACTOR system message with `parser.get_format_instructions()` inserted through `partial`, the ticket text alone as the human message, my function, then `PydanticOutputParser`. A failed parse is retried up to 2 times, appending the bad reply and a `VALIDATION ERROR:` message. A ticket that still fails is recorded as `manual_review` and the run continues.

| Outcome | Count |
|---|---|
| Valid on the first attempt | 118 |
| Valid after one retry | 28 |
| manual_review | 4 (the four unreadable "..." tickets) |

First-attempt failures: 32 in total. 16 were not valid JSON (12 chatty replies and 4 unreadable tickets) and 16 were valid JSON that broke the schema (6 with urgency out of range, 10 with a category outside the list). 23 rate-limited responses were recovered. Among the 146 valid records, 31 have wants_refund true and 75 have a null subscriber_id.

In production, manual_review tickets would go into a queue for a human agent, with the raw text and the validation errors attached. They would also be logged, so repeated failure patterns can be fixed in the prompt.

### 4. Retrieval-augmented policy assistant
Embedding function: Chroma's `ONNXMiniLM_L6_V2` with onnxruntime 1.20.1 (PyTorch could not be loaded on this machine).

**Deviation from the brief:** Chroma's native vector index crashed the Python process on this Windows machine (exit code -1073741819), even in a test with fake vectors and no embedder. Retrieval therefore keeps the ONNX embeddings of the chunks in memory and ranks them by cosine similarity with numpy. The model, the chunking and the similarity measure are the same as a Chroma cosine collection would use, so only the storage and search layer differs.

| Check | Result |
|---|---|
| Chunks at size 400 / overlap 60 | 13 (cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2) |
| Correct file in top 3 / top-1 file correct (12 answerable questions) | 12 of 12 / 12 of 12 |
| Top-1 similarity, answerable | 0.334 to 0.637 (mean 0.514) |
| Top-1 similarity, unanswerable | 0.069, -0.047, 0.295, 0.304 |
| Keyword baseline, top-1 file correct | 9 of 12 |
| Rejection threshold (midpoint) | 0.319 |
| Grounded answers containing the expected fact | 12 of 12 |
| Unanswerable questions getting the fallback sentence | 4 of 4 |
| Distinct ungrounded answers (16 questions) | 1 (the same invented answer for all) |
| Size 200 / overlap 30: chunks | 25 |
| Size 200 / overlap 30: fact in top-3 chunks | 11 of 12 (400/60: 12 of 12) |
| Size 200 / overlap 30: grounded answers with fact | 8 of 12 (400/60: 12 of 12) |

Margin: the lowest answerable similarity is 0.334 and the highest unanswerable is 0.304, so the window is only 0.030 wide. A different embedding build could move a borderline question. None flipped in my run.

Meaning-based search beats keyword matching here because the questions are phrased differently from the policy text ("top-up money" against "recharge", "get it back" against "returned"), so keyword overlap found the right file for only 9 of 12 while embeddings found it for 12 of 12. The unanswerable question closest to an answerable one is international roaming (0.304), with student discount (0.295) close behind. Both sound like plan or billing topics, so they score just under the lowest answerable question (0.334).

Smaller chunks lost information because, at 200 characters, a sentence and the context that gives it meaning are often split across chunks. The expected fact then missed the top 3 for one question, and the model received fragments, so only 8 of 12 grounded answers contained the fact against 12 of 12 at 400 characters.

### 5. Retention copilot (`copilot.py`)
For each of the 15 subscribers in `outputs/retention_priority.csv`: tenure and failed recharges are read from SQLite with SQL, the full feature row is built with the shared `features.py`, None values are converted to NaN, and the subscriber is re-scored with `outputs/churn_model.joblib`. The re-scored probability agrees with the file to 4 decimals (asserted). The risk band is High at probability 0.40 or above, Medium at 0.20 or above, otherwise Low. The segment name comes from `outputs/segments.csv`, the top 3 policy chunks are retrieved, and the model is called with a RETENTION BRIEF system message and the FACTS / POLICY CONTEXT user message. The reply is validated with a Pydantic `RetentionBrief` plus checks that subscriber_id and risk_band match what was sent and that policy_source is a real policy file, with the same retry approach as the extraction task.

Results: 15 of 15 briefs valid (1 rate limit recovered). Risk bands: 14 High, 1 Medium. TP01015 has probability 0.402, right on the 0.40 cut-off, so on another build it could fall to Medium.

| Rule from the policy text | Briefs |
|---|---|
| High with 3 or more failed recharges: auto-renew setup call and 7 day grace extension | 4 |
| High, otherwise tenure 12 months or more: loyalty discount of 15 percent on the next three recharges | 4 |
| High, otherwise: free add-on pack for 2 months | 6 |
| Medium or Low: no retention offer applies | 1 |

All 15 briefs follow the rule, and every High brief cites `retention_offers_policy.txt`. The counts depend on my Part B model and are consistent with its probabilities. Output: `outputs/retention_briefs.jsonl`.

## Limitations and Next Steps
1. All data is synthetic and generated by one script, so real subscribers would behave differently and the model would likely perform worse.
2. There is a single observation window (October 2025 to March 2026) and a single churn month, so seasonality and drift over time are not tested.
3. A deterministic mock replaces a real language model. Its classification and extraction results are repeatable but will differ with a real model.
4. The revenue-at-risk priority list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.
5. The retrieval rejection threshold has a margin of only 0.030, so a different embedding build could flip a borderline question.
6. Chroma's native index crashed on my machine, so retrieval uses numpy cosine similarity over the same embeddings instead of a Chroma collection.
7. The churn model's validation cost curve is nearly flat, so the chosen thresholds could differ on another library build.
8. Next steps: try a real hosted model through `LLM_MODE=live`, refit the model on rolling windows, add mixed-intent tickets to the few-shot examples, and test the retention offers in a controlled pilot.