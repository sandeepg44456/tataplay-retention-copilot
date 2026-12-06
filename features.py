import numpy as np
import pandas as pd

SNAP = pd.Timestamp("2026-03-31")

NUM_COLS = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr",
            "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
            "channels_watched", "support_calls_90d",
            "n_success_6m", "n_failed_6m", "recency_days"]
CAT_COLS = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUM_COLS + CAT_COLS


def recharge_features(rech):
    """Per-subscriber recharge features as of 2026-03-31.

    rech: clean recharges with columns subscriber_id, recharge_date, status.
    Returns a frame indexed by subscriber_id with n_success_6m, n_failed_6m, recency_days.
    """
    rech = rech.copy()
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])
    ok = rech[rech["status"] == "success"]
    out = pd.DataFrame({
        "n_success_6m": ok.groupby("subscriber_id").size(),
        "n_failed_6m": rech[rech["status"] == "failed"].groupby("subscriber_id").size(),
        "recency_days": (SNAP - ok.groupby("subscriber_id")["recharge_date"].max()).dt.days,
    })
    return out


def build_features(subs, rech):
    """Join subscriber columns with recharge features.

    Subscribers without recharge rows get 0 for both counts; recency_days stays
    missing when there is no successful recharge. Nothing else is imputed here.
    """
    rf = recharge_features(rech)
    df = subs.merge(rf, left_on="subscriber_id", right_index=True, how="left")
    df[["n_success_6m", "n_failed_6m"]] = df[["n_success_6m", "n_failed_6m"]].fillna(0)
    return df