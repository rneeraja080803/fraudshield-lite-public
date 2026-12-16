"""Feature engineering for FraudShield Lite.

IEEE-CIS has no customer ID, so we build a proxy 'uid' from card and address
columns. Every behavior feature uses ONLY transactions that happened BEFORE
the current one for the same uid, so nothing from the future leaks in.
"""
import numpy as np
import pandas as pd

TIME_COL = "TransactionDT"
AMT_COL = "TransactionAmt"
BIG = 10**9  # larger than any TransactionDT value, used for the group+time key

TIME_FEATURES = ["hour", "day_of_week", "amt_log", "amt_cents"]
BEHAVIOR_FEATURES = [
    "uid_prev_count",      # how many earlier transactions this uid has
    "secs_since_prev",     # time since this uid's previous transaction
    "uid_count_1h",        # transactions by this uid in the previous hour
    "uid_count_24h",       # ... in the previous 24 hours
    "amt_vs_uid_mean",     # amount / average of this uid's earlier amounts
    "amt_minus_prev",      # amount minus this uid's previous amount
]


def add_basic_features(df):
    df = df.copy()
    df["hour"] = (df[TIME_COL] // 3600) % 24
    df["day_of_week"] = (df[TIME_COL] // 86400) % 7
    df["amt_log"] = np.log1p(df[AMT_COL])
    df["amt_cents"] = ((df[AMT_COL] * 100) % 100).round()
    return df


def _count_in_window(uid_code, t, window):
    """For each row (sorted by uid, time): number of earlier rows of the same
    uid within `window` seconds. Fully vectorised, no python loop per group."""
    uid_code = uid_code.astype(np.int64)
    t = t.astype(np.int64)
    key = uid_code * BIG + t
    start = np.searchsorted(key, uid_code * BIG + (t - window), side="left")
    return np.arange(len(key)) - start


def add_behavior_features(df, uid_cols=("card1", "card2", "addr1")):
    """Add per-customer history features. Returns df in original row order."""
    df = df.copy()
    df["_orig_idx"] = np.arange(len(df))

    cols = [c for c in uid_cols if c in df.columns]
    df["uid"] = df[cols].fillna(-1).astype(str).agg("_".join, axis=1)
    df["_uid_code"] = df["uid"].factorize()[0]

    df = df.sort_values(["_uid_code", TIME_COL]).reset_index(drop=True)
    g = df.groupby("_uid_code")
    t = df[TIME_COL].to_numpy()
    codes = df["_uid_code"].to_numpy()

    df["uid_prev_count"] = g.cumcount()
    df["secs_since_prev"] = g[TIME_COL].diff()
    df["uid_count_1h"] = _count_in_window(codes, t, 3600)
    df["uid_count_24h"] = _count_in_window(codes, t, 86400)

    # expanding mean of PREVIOUS amounts (current row excluded)
    cum_amt = g[AMT_COL].cumsum() - df[AMT_COL]
    prev_mean = cum_amt / df["uid_prev_count"].replace(0, np.nan)
    df["amt_vs_uid_mean"] = df[AMT_COL] / prev_mean
    df["amt_minus_prev"] = df[AMT_COL] - g[AMT_COL].shift(1)

    df = df.sort_values("_orig_idx").drop(columns=["_orig_idx", "_uid_code"])
    return df.reset_index(drop=True)


def build_features(df):
    """Full pipeline. Sort by time FIRST so 'previous' really means earlier."""
    df = df.sort_values(TIME_COL).reset_index(drop=True)
    df = add_basic_features(df)
    df = add_behavior_features(df)
    return df