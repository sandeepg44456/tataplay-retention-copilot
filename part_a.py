import pandas as pd

subs = pd.read_csv("data/raw/subscribers.csv")
rech = pd.read_csv("data/raw/recharges.csv")

# ---------- general audit for both tables ----------
for name, df in [("subscribers", subs), ("recharges", rech)]:
    print(f"\n===== {name} =====")
    print("shape:", df.shape)
    print(df.dtypes)
    miss = pd.DataFrame({"missing": df.isna().sum(),
                         "pct": (df.isna().mean() * 100).round(2)})
    print(miss)

# ---------- subscribers: specific figures ----------
print("\n--- subscribers figures ---")
print("rows:", len(subs))
print("exact duplicate rows:", subs.duplicated().sum())
print("distinct subscriber_id:", subs["subscriber_id"].nunique())
print("blank age:", subs["age"].isna().sum())
print("age outside 10-100:", ((subs["age"] < 10) | (subs["age"] > 100)).sum())
print("blank payment_mode:", subs["payment_mode"].isna().sum())
print("distinct raw city spellings:", subs["city"].nunique())
print("distinct raw auto_renew spellings:", subs["auto_renew"].nunique())
print("blank next_cycle_recharge_inr:", subs["next_cycle_recharge_inr"].isna().sum())

# ---------- recharges: specific figures ----------
print("\n--- recharges figures ---")
print("rows:", len(rech))
print("exact duplicate rows:", rech.duplicated().sum())
print("distinct recharge_id:", rech["recharge_id"].nunique())
print("non-numeric amount_inr:", pd.to_numeric(rech["amount_inr"], errors="coerce").isna().sum())
print("distinct raw status spellings:", rech["status"].nunique())
print("orphan recharge rows:", (~rech["subscriber_id"].isin(subs["subscriber_id"])).sum())


import os

# ================= CLEAN SUBSCRIBERS =================
s = subs.drop_duplicates().copy()
print("\n--- cleaning subscribers ---")
print("after dedup:", len(s))

s["city"] = s["city"].str.strip().str.lower()
city_map = {"bangalore": "bengaluru", "bombay": "mumbai", "madras": "chennai",
            "calcutta": "kolkata", "new delhi": "delhi", "hyd": "hyderabad"}
s["city"] = s["city"].replace(city_map).str.title()
print(s["city"].value_counts())

auto_map = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
s["auto_renew"] = s["auto_renew"].str.strip().str.lower().map(auto_map)
print(s["auto_renew"].value_counts())

bad_age = (s["age"] < 10) | (s["age"] > 100)
print("ages turned to missing:", bad_age.sum())
s.loc[bad_age, "age"] = float("nan")
print("missing age now:", s["age"].isna().sum())
print("missing payment_mode:", s["payment_mode"].isna().sum())
print("churned:", s["churned"].sum(), f"({s['churned'].mean()*100:.2f}%)")

# ================= CLEAN RECHARGES =================
r = rech.drop_duplicates().copy()
print("\n--- cleaning recharges ---")
print("after dedup:", len(r))
r = r[r["subscriber_id"].isin(s["subscriber_id"])].copy()
print("after removing orphans:", len(r))

r["status"] = r["status"].str.strip().str.lower()
num = pd.to_numeric(r["amount_inr"], errors="coerce")
bad_amt = num.isna()
print("amounts rebuilt:", bad_amt.sum())
rebuilt = r.loc[bad_amt, "subscriber_id"].map(s.set_index("subscriber_id")["monthly_recharge_inr"])
num[bad_amt] = rebuilt
r["amount_inr"] = num
r["recharge_date"] = pd.to_datetime(r["recharge_date"])
print(r["status"].value_counts())
print("total successful amount:", r.loc[r["status"] == "success", "amount_inr"].sum())

# ================= SAVE =================
plans = pd.read_csv("data/raw/plans.csv")
os.makedirs("data/clean", exist_ok=True)
s.to_csv("data/clean/subscribers.csv", index=False)
r.to_csv("data/clean/recharges.csv", index=False)
plans.to_csv("data/clean/plans.csv", index=False)
print("\nsaved clean CSVs")

import sqlite3

# ================= SQLITE =================
if os.path.exists("data/tataplay.db"):
    os.remove("data/tataplay.db")
con = sqlite3.connect("data/tataplay.db")
s.to_sql("subscribers", con, index=False)
r2 = r.copy()
r2["recharge_date"] = r2["recharge_date"].dt.strftime("%Y-%m-%d")
r2.to_sql("recharges", con, index=False)
plans.to_sql("plans", con, index=False)

# split queries.sql into the four queries
sql_text = open("sql/queries.sql").read()
queries = [q.strip() for q in sql_text.split(";") if q.strip()]
q1, q2, q3, q4 = [pd.read_sql_query(q, con) for q in queries]

print("\n--- Q1 revenue by plan ---")
print(q1)
# confirm Premium row with pandas
chk = (r[r["status"] == "success"].merge(s[["subscriber_id", "plan_id"]], on="subscriber_id")
         .merge(plans[["plan_id", "plan_name"]], on="plan_id")
         .groupby("plan_name")
         .agg(revenue=("amount_inr", "sum"), avg=("amount_inr", "mean"),
              subs=("subscriber_id", "nunique")))
print("pandas check (Premium):")
print(chk.loc["Premium"])

print("\n--- Q2 never successfully recharged ---")
print("subscribers:", len(q2), "| with tenure_months = 0:", (q2["tenure_months"] == 0).sum())

print("\n--- Q3 ranking ---")
print("rank 1 per city:")
print(q3[q3["rnk"] == 1].groupby("city").size())
print("row_number = 1 per city:")
print(q3[q3["row_num"] == 1].groupby("city").size())
print("Kolkata first four rows:")
print(q3[q3["city"] == "Kolkata"].head(4))

print("\n--- Q4 running total TP00010 ---")
print(q4)
con.close()
print("\nsaved data/tataplay.db")