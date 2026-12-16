"""Build the demo profiles used by the web app.

Saves models/profiles.json. It contains ONLY aggregate statistics (medians, most
common values, and the value of each signal most linked to fraud or to honest
payments). It never contains real transactions.

Run from the project root:
    python src\\makeappfiles.py            (picks K automatically)
    python src\\makeappfiles.py --k 25     (force a value)
"""
import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd

from features import add_basic_features
from utils import TARGET, TIME_COL, load_data, time_split

parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", default="data")
parser.add_argument("--nrows", type=int, default=None)
parser.add_argument("--k", type=int, default=None,
                    help="how many of the model's strongest signals to set")
args = parser.parse_args()

EDITABLE = ["TransactionAmt", "hour", "ProductCD", "card4", "card6",
            "P_emaildomain", "DeviceType"]
KS = [5, 10, 25, 50, 100]
MIN_COUNT = 300          # ignore values seen fewer times than this

bundle = joblib.load("models/fraudshield.joblib")
model, features = bundle["model"], bundle["features"]
cat_cols, cats, threshold = bundle["cat_cols"], bundle["categories"], bundle["threshold"]
editable = [c for c in EDITABLE if c in features]

# ---- 1. Load the TRAINING part of the data (same split as before) ----------
df = load_data(args.data_dir, args.nrows)
df = df.sort_values(TIME_COL).reset_index(drop=True)
df = add_basic_features(df)
train, _, _ = time_split(df)
print(f"Training rows: {len(train)}  (fraud {int(train[TARGET].sum())})")


# ---- 2. Aggregates only -----------------------------------------------------
def typical(cols):
    out = {}
    for c in cols:
        s = train[c].dropna()
        if s.empty:
            out[c] = None
        elif c in cat_cols:
            out[c] = str(s.mode().iloc[0])
        else:
            out[c] = float(s.median())
    return out


_cache = {}


def extreme(col, riskiest):
    """The value of one signal most linked to fraud (riskiest=True) or to honest payments."""
    key = (col, riskiest)
    if key in _cache:
        return _cache[key]
    s = train[[col, TARGET]].dropna(subset=[col])
    result = None
    if len(s):
        if col in cat_cols:
            g = s.groupby(col, observed=True)[TARGET].agg(["mean", "count"])
            g = g[g["count"] >= MIN_COUNT]
            if len(g):
                result = str(g["mean"].idxmax() if riskiest else g["mean"].idxmin())
        else:
            try:
                bins = pd.qcut(s[col], q=10, duplicates="drop")
                g = s.groupby(bins, observed=True)[TARGET].mean()
                best = g.idxmax() if riskiest else g.idxmin()
                result = float(s.loc[bins == best, col].median())
            except ValueError:
                result = None
    _cache[key] = result
    return result


def make_row(values):
    """One-row table in the exact format the model expects."""
    X = pd.DataFrame([{f: values.get(f) for f in features}], columns=features)
    for c in features:
        if c in cat_cols:
            X[c] = pd.Categorical(X[c], categories=cats[c])
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce")
    amt = values.get("TransactionAmt")
    if amt is not None and "amt_log" in features:
        X["amt_log"] = np.log1p(amt)
    if amt is not None and "amt_cents" in features:
        X["amt_cents"] = round((amt * 100) % 100)
    return X


def score(values):
    return float(model.predict_proba(make_row(values))[0, 1])


gain = model.booster_.feature_importance("gain")
top = [features[i] for i in np.argsort(-gain)]
base = typical(features)


def scenario(riskiest, k):
    cols = list(dict.fromkeys(top[:k] + editable))
    prof = dict(base)
    for c in cols:
        v = extreme(c, riskiest)
        if v is not None:
            prof[c] = v
    return prof


# ---- 3. Check how the patterns score, for several values of K ---------------
rows = {}
for k in KS:
    rows[k] = (score(scenario(False, k)), score(scenario(True, k)))
lines = [f"Flag cutoff: {threshold:.1%}",
         f"Typical payment (all averages): {score(base):.1%}", "",
         " K   safe-looking   suspicious"]
for k in KS:
    lines.append(f"{k:>3}   {rows[k][0]:>10.1%}   {rows[k][1]:>10.1%}")

# ---- 4. Choose K: the smallest one that is clearly above the cutoff ---------
if args.k is not None:
    chosen = args.k
else:
    clear = [k for k in KS if rows[k][1] >= 2 * threshold and rows[k][0] < threshold]
    chosen = clear[0] if clear else KS[-1]
lines += ["", f"Chosen K = {chosen}"]
report = "\n".join(lines)
print("\n" + report)
os.makedirs("reports", exist_ok=True)
with open("reports/profile_check.txt", "w") as f:
    f.write(report + "\n")

# ---- 5. Save the profiles for the app --------------------------------------
options = {}
for c in editable:
    if c in cat_cols:
        options[c] = [str(v) for v in train[c].value_counts().head(15).index]
profiles = {"k": chosen, "options": options,
            "profiles": {"baseline": base,
                         "safe": scenario(False, chosen),
                         "risky": scenario(True, chosen)}}
with open("models/profiles.json", "w") as f:
    json.dump(profiles, f, indent=1)
print("\nSaved models/profiles.json (aggregate statistics only, no real transactions)")
print("Saved reports/profile_check.txt")
