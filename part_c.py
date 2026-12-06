import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
subs = pd.read_csv("data/clean/subscribers.csv")

# ============ 1 K-means table ============
cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
sc = StandardScaler().fit(subs[cols])
Z = sc.transform(subs[cols])
print("K, inertia, silhouette")
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
    print(f"  {k}  {km.inertia_:8.1f}  {silhouette_score(Z, km.labels_):.3f}")

# ============ 2 profile chosen K ============
K = 4
kmeans = KMeans(n_clusters=K, n_init=10, random_state=42).fit(Z)
subs["segment_id"] = kmeans.labels_
prof = subs.groupby("segment_id").agg(size=("subscriber_id", "size"),
        tenure=("tenure_months", "mean"), hours=("hours_watched_per_week", "mean"),
        recharge=("monthly_recharge_inr", "mean"), churn=("churned", "mean")).round(2)
print("\nsegment profile:\n", prof)
premium = prof["recharge"].idxmax(); atrisk = prof["churn"].idxmax()
print("Premium segment id:", premium, "| At-Risk segment id:", atrisk)

# --- hand assignment of a new subscriber ---
new = pd.DataFrame([[4, 15, 520]], columns=cols)
zn = sc.transform(new)[0]
d = np.sqrt(((kmeans.cluster_centers_ - zn) ** 2).sum(axis=1))
print("\ndistances to centroids:", d.round(3), "| nearest:", int(d.argmin()))
print("kmeans.predict agrees:", int(kmeans.predict(sc.transform(new))[0]) == int(d.argmin()))

# ============ segment names ============
NAMES = {0: "Budget Light Viewers", 1: "Steady Families"}
for sid in prof.index:
    NAMES.setdefault(sid, f"Segment {sid}")
NAMES[premium] = "Premium"
NAMES[atrisk] = "At-Risk"
subs["segment_name"] = subs["segment_id"].map(NAMES)
print("\nsegment names:", {int(k): v for k, v in NAMES.items()})
subs[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)
print("segments.csv rows:", len(subs))

# ============ 3a collinearity ============
beh = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
corr = subs[beh].corr()
print("\ncorrelation matrix:\n", corr.round(3))
for i in range(4):
    for j in range(i + 1, 4):
        if abs(corr.iloc[i, j]) > 0.9:
            print("  |r| > 0.9:", beh[i], beh[j], round(corr.iloc[i, j], 3))

# ============ 3b spend model (stayers only) ============
feats = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
         "sports_hours_per_week", "channels_watched", "support_calls_90d"]
stay = subs[subs["churned"] == 0]
Xtr, Xte, ytr, yte = train_test_split(stay[feats], stay["next_cycle_recharge_inr"], test_size=0.2, random_state=42)
print("\ntrain/test rows:", len(Xtr), len(Xte))
alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def pipe(m):
    """StandardScaler then regression model."""
    return Pipeline([("sc", StandardScaler()), ("m", m)])


fits = {"linear": pipe(LinearRegression()).fit(Xtr, ytr)}
for name, model in [("ridge", Ridge()), ("lasso", Lasso(max_iter=10000))]:
    gs = GridSearchCV(pipe(model), {"m__alpha": alphas}, cv=5, scoring="r2").fit(Xtr, ytr)
    fits[name] = gs.best_estimator_
    print(f"{name}: best alpha {gs.best_params_['m__alpha']}, CV R2 {gs.best_score_:.4f}")
for name, m in fits.items():
    p = m.predict(Xte)
    print(f"{name}: test R2 {r2_score(yte, p):.4f} MAE {mean_absolute_error(yte, p):.1f} "
          f"RMSE {np.sqrt(mean_squared_error(yte, p)):.1f}")

# ============ 3c Lasso zeros ============
lc = pd.Series(fits["lasso"].named_steps["m"].coef_, index=feats)
print("\nlasso coefficients:\n", lc.round(3))
print("exactly zero:", list(lc[lc == 0].index))

# ============ 3d stability ============
print("\nstability (std of hours_watched_per_week coefficient over 5 subsamples)")
j = feats.index("hours_watched_per_week")
for label, model_fn in [("linear", lambda: LinearRegression()), ("ridge a=30", lambda: Ridge(alpha=30))]:
    cs = []
    for k in range(5):
        Xs = Xtr.sample(frac=0.8, random_state=k)
        cs.append(pipe(model_fn()).fit(Xs, ytr.loc[Xs.index]).named_steps["m"].coef_[j])
    print(f"  {label}: ddof=0 {np.std(cs):.2f} | ddof=1 {np.std(cs, ddof=1):.2f}")

# ============ 4 revenue at risk ============
ts = pd.read_csv("outputs/test_scores.csv").merge(
    subs[["subscriber_id"] + feats + ["segment_name"]], on="subscriber_id", how="left")
ts["predicted_next_recharge_inr"] = fits["ridge"].predict(ts[feats])
ts["revenue_at_risk_inr"] = ts["churn_probability"] * ts["predicted_next_recharge_inr"]
top = ts.sort_values("revenue_at_risk_inr", ascending=False).head(15)
top[["subscriber_id", "churn_probability", "predicted_next_recharge_inr",
     "revenue_at_risk_inr", "segment_name", "churned"]].to_csv("outputs/retention_priority.csv", index=False)
print("\ntop 15:\n", top[["subscriber_id", "churn_probability", "revenue_at_risk_inr", "segment_name", "churned"]].round(3))
print("sum revenue at risk:", round(top["revenue_at_risk_inr"].sum(), 2), "| churned among top 15:", int(top["churned"].sum()))