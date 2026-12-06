import json, os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from features import build_features, NUM_COLS, CAT_COLS, FEATURES

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
os.makedirs("outputs", exist_ok=True)
COST_MISS, COST_OFFER = 1200, 300
LEAK = ["closure_request_logged", "next_cycle_recharge_inr"]

# ============ 2(a)(b) modelling table and split ============
subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")
df = build_features(subs, rech)
print("rows:", len(df), "| recency_days missing:", df["recency_days"].isna().sum())
print("class balance:", df["churned"].sum(), "of", len(df), f"({df['churned'].mean()*100:.2f}%)")

y = df["churned"]
X_all = df[FEATURES + LEAK]                      # leak columns kept ONLY for the experiment
X_tmp, X_test_all, y_tmp, y_test = train_test_split(X_all, y, test_size=0.2, stratify=y, random_state=42)
X_train_all, X_val_all, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42)
X_train, X_val, X_test = X_train_all[FEATURES], X_val_all[FEATURES], X_test_all[FEATURES]
print("train/val/test:", len(X_train), len(X_val), len(X_test),
      "| churners:", y_train.sum(), y_val.sum(), y_test.sum())


def make_pre(num, cat):
    """ColumnTransformer: median+scale for numbers, most-frequent+one-hot for categories."""
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat)])


def make_pipe(clf):
    """Full pipeline = preprocessing + classifier."""
    return Pipeline([("pre", make_pre(NUM_COLS, CAT_COLS)), ("clf", clf)])


def scores(pipe, X, y_true):
    """accuracy, precision, recall, F1 of the churn class."""
    p = pipe.predict(X)
    return (accuracy_score(y_true, p), precision_score(y_true, p, zero_division=0),
            recall_score(y_true, p), f1_score(y_true, p, zero_division=0))


# ============ 2(c) leakage experiment ============
print("\n=== LEAKAGE EXPERIMENT (validation) ===")
leak_pipe = Pipeline([("pre", make_pre(NUM_COLS + ["next_cycle_recharge_inr"], CAT_COLS + ["closure_request_logged"])),
                      ("clf", RandomForestClassifier(n_estimators=100, random_state=42))])
leak_pipe.fit(X_train_all, y_train)
p = leak_pipe.predict(X_val_all)
print(f"WITH leakage   : accuracy {accuracy_score(y_val, p):.3f}  F1 {f1_score(y_val, p):.3f}")
clean_rf = make_pipe(RandomForestClassifier(n_estimators=100, random_state=42)).fit(X_train, y_train)
p = clean_rf.predict(X_val)
print(f"WITHOUT leakage: accuracy {accuracy_score(y_val, p):.3f}  F1 {f1_score(y_val, p):.3f}")

# ============ 3 preprocessing, fit on training rows only ============
print("\n=== PREPROCESSING ===")
pre = make_pre(NUM_COLS, CAT_COLS).fit(X_train)
Xt = pre.transform(X_train)
print("output columns:", Xt.shape[1])
num_pipe = pre.named_transformers_["num"]
print("learned median age:", num_pipe.named_steps["imp"].statistics_[NUM_COLS.index("age")])
print("scaler mean tenure (train):", round(num_pipe.named_steps["sc"].mean_[0], 2),
      "| full-data mean:", round(df["tenure_months"].mean(), 2))
print("missing values after transform:", int(np.isnan(Xt).sum()))

# ============ 4 baseline, simple models, overfitting ============
print("\n=== BASELINE AND SIMPLE MODELS (validation) ===")
base = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
bp = base.predict(X_val)
print(f"majority baseline: accuracy {accuracy_score(y_val, bp):.3f}  F1 {f1_score(y_val, bp, zero_division=0):.3f}")
lr = make_pipe(LogisticRegression(max_iter=1000)).fit(X_train, y_train)
print("logistic regression acc/prec/rec/F1: %.3f / %.3f / %.3f / %.3f" % scores(lr, X_val, y_val))
for name, clf in [("decision tree (unrestricted)", DecisionTreeClassifier(random_state=42)),
                  ("random forest (default)", RandomForestClassifier(n_estimators=100, random_state=42))]:
    m = make_pipe(clf).fit(X_train, y_train)
    print(f"{name}: train accuracy {accuracy_score(y_train, m.predict(X_train)):.3f} | "
          f"validation F1 {f1_score(y_val, m.predict(X_val)):.3f}")
print("\ndepth sweep (decision tree): depth, train accuracy, validation F1")
for d in range(1, 11):
    m = make_pipe(DecisionTreeClassifier(max_depth=d, random_state=42)).fit(X_train, y_train)
    print(f"  {d:2d}  {accuracy_score(y_train, m.predict(X_train)):.3f}  {f1_score(y_val, m.predict(X_val)):.3f}")

# ============ 5 tuning with cross-validation (training rows only) ============
print("\n=== GRID SEARCH ===")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
lr_gs = GridSearchCV(make_pipe(LogisticRegression(max_iter=1000)),
                     {"clf__C": [0.01, 0.1, 1, 10, 100]}, cv=cv, scoring="f1", n_jobs=-1).fit(X_train, y_train)
rf_gs = GridSearchCV(make_pipe(RandomForestClassifier(random_state=42)),
                     {"clf__n_estimators": [50, 100, 150], "clf__max_depth": [3, 4, 5, 6, 8],
                      "clf__max_features": [3, 4, 5]}, cv=cv, scoring="f1", n_jobs=-1).fit(X_train, y_train)
for name, gs in [("logistic regression", lr_gs), ("random forest", rf_gs)]:
    n = len(gs.cv_results_["params"])
    i = gs.best_index_
    print(f"{name}: {n} combinations, {n*5} fits | best {gs.best_params_} | "
          f"CV F1 mean {gs.cv_results_['mean_test_score'][i]:.3f} std {gs.cv_results_['std_test_score'][i]:.3f}")
print("LR CV F1 by C:", dict(zip([0.01, 0.1, 1, 10, 100], np.round(lr_gs.cv_results_["mean_test_score"], 3))))

# ============ 6 threshold by cost on validation, then test once ============
print("\n=== THRESHOLD BY COST ===")
thresholds = np.round(np.arange(0.10, 0.9001, 0.05), 2)


def cost_at(proba, y_true, t):
    """1200 x missed churners + 300 x needless offers at threshold t."""
    pred = proba >= t
    yt = np.asarray(y_true)
    return COST_MISS * int(((~pred) & (yt == 1)).sum()) + COST_OFFER * int((pred & (yt == 0)).sum())


models = {"random forest": rf_gs.best_estimator_, "logistic regression": lr_gs.best_estimator_}
chosen = {}
for name, m in models.items():
    pv = m.predict_proba(X_val)[:, 1]
    costs = [cost_at(pv, y_val, t) for t in thresholds]
    k = int(np.argmin(costs))                       # ties go to the lowest threshold
    chosen[name] = (float(thresholds[k]), costs[k])
    print(f"{name}: best threshold {thresholds[k]:.2f}, validation cost INR {costs[k]:,}")
    print("   cost curve:", dict(zip(thresholds.tolist(), costs)))

selected = min(chosen, key=lambda n: chosen[n][1])      # chosen on VALIDATION cost only
print("\nselected model (lowest validation cost):", selected)

print("\n=== TEST SET (used once) ===")
no_action = COST_MISS * int(y_test.sum())
offer_all = COST_OFFER * int((y_test == 0).sum())
print(f"no action: INR {no_action:,} | offer everybody: INR {offer_all:,}")
test_res = {}
for name, m in models.items():
    t = chosen[name][0]
    pt = m.predict_proba(X_test)[:, 1]
    pred = (pt >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    pr, rc, f1 = precision_score(y_test, pred), recall_score(y_test, pred), f1_score(y_test, pred)
    c = COST_MISS * fn + COST_OFFER * fp
    test_res[name] = (rc, f1, c)
    print(f"{name} @ {t:.2f}: TN {tn} FP {fp} FN {fn} TP {tp} | precision {pr:.3f} recall {rc:.3f} "
          f"F1 {f1:.3f} | cost INR {c:,}")
rc, f1, c = test_res[selected]
print(f"\nbars for {selected}: cost {c:,} <= {0.6*no_action:,.0f}? {c <= 0.6*no_action} | "
      f"recall {rc:.3f} >= 0.55? {rc >= 0.55} | F1 {f1:.3f} >= 0.50? {f1 >= 0.50}")

# ============ 7 explain, persist, score ============
print("\n=== EXPLAIN ===")
rf_best = rf_gs.best_estimator_
names = rf_best.named_steps["pre"].get_feature_names_out()
imp = pd.Series(rf_best.named_steps["clf"].feature_importances_, index=names).sort_values(ascending=False)
print("top 5 random-forest features:\n", imp.head(5).round(3))
lr_best = lr_gs.best_estimator_
coef = pd.Series(lr_best.named_steps["clf"].coef_[0],
                 index=lr_best.named_steps["pre"].get_feature_names_out())
print("logistic coefficients:\n", coef[["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m",
                                         "num__recency_days"]].round(3))

final = models[selected]
joblib.dump(final, "outputs/churn_model.joblib")
reloaded = joblib.load("outputs/churn_model.joblib")
same = np.array_equal(final.predict_proba(X_test)[:, 1], reloaded.predict_proba(X_test)[:, 1])
print("\nreloaded model reproduces test probabilities exactly:", same)
t = chosen[selected][0]
print("reloaded model reproduces test predictions exactly:",
      np.array_equal(final.predict_proba(X_test)[:, 1] >= t, reloaded.predict_proba(X_test)[:, 1] >= t))

out = pd.DataFrame({"subscriber_id": df.loc[X_test.index, "subscriber_id"].values,
                    "churn_probability": reloaded.predict_proba(X_test)[:, 1],
                    "churned": y_test.values})
out.to_csv("outputs/test_scores.csv", index=False)
print("test_scores.csv rows:", len(out))
json.dump({"selected": selected, "threshold": t}, open("outputs/model_choice.json", "w"))