"""Week 2: behavior features, ablation study, imbalance-handling comparison.

Run from the project root:
    python src/week2_features.py --nrows 200000
    python src/week2_features.py                    # full data
"""
import argparse
import os
import warnings

import lightgbm as lgb
import pandas as pd

from features import BEHAVIOR_FEATURES, TIME_FEATURES, build_features
from utils import TARGET, TIME_COL, evaluate, load_data, time_split

warnings.filterwarnings("ignore", message="Constructing a Categorical")

parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", default="data")
parser.add_argument("--nrows", type=int, default=None)
args = parser.parse_args()
os.makedirs("reports", exist_ok=True)

# ---- 1. Load, build features, split by time -------------------------
df = load_data(args.data_dir, args.nrows)
df = build_features(df)              # uses only past data per customer
train, valid, test = time_split(df)  # test stays untouched until the end
print(f"train {len(train)}  valid {len(valid)}  test {len(test)}")

NON_FEATURES = [TARGET, "TransactionID", TIME_COL, "uid"]
new_cols = set(TIME_FEATURES + BEHAVIOR_FEATURES)
raw_features = [c for c in df.columns if c not in NON_FEATURES and c not in new_cols]
cat_cols = [c for c in raw_features if not pd.api.types.is_numeric_dtype(df[c])]


def to_lgb(frame, cols, cats=None):
    X = frame[cols].copy()
    for c in [c for c in cols if c in cat_cols]:
        X[c] = pd.Categorical(X[c], categories=None if cats is None else cats[c])
    return X


def fit_lgb(cols, tr, va, pos_weight=None, name=""):
    """Train LightGBM on `tr`, evaluate on `va`. Returns (model, metrics)."""
    X_tr = to_lgb(tr, cols)
    cats = {c: X_tr[c].cat.categories for c in cols if c in cat_cols}
    X_va = to_lgb(va, cols, cats)
    model = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=63,
        scale_pos_weight=pos_weight or 1.0, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, random_state=42, verbose=-1,
    )
    model.fit(X_tr, tr[TARGET])
    p = model.predict_proba(X_va)[:, 1]
    return model, evaluate(name, va[TARGET], p, threshold=0.5)


neg_pos = (1 - train[TARGET].mean()) / train[TARGET].mean()

# ---- 2. ABLATION: what does each feature layer add? -----------------
# Same model, same split, no class weighting. Only the features change.
print("\n########## ABLATION ##########")
ablation = []
sets = {
    "A. raw features": raw_features,
    "B. + time/amount features": raw_features + TIME_FEATURES,
    "C. + behavior features": raw_features + TIME_FEATURES + BEHAVIOR_FEATURES,
}
for name, cols in sets.items():
    model, res = fit_lgb(cols, train, valid, pos_weight=None, name=name)
    ablation.append(res)
best_model, best_cols = model, cols      # last set (C) is the full one

ab = pd.DataFrame(ablation).round(4)
ab.to_csv("reports/week2_ablation.csv", index=False)
print("\n", ab.to_string(index=False))

# ---- 3. IMBALANCE HANDLING (full feature set) ------------------------
# Everything below modifies the TRAINING set only. Valid stays untouched.
print("\n########## IMBALANCE HANDLING ##########")
imb = []
_, r = fit_lgb(best_cols, train, valid, pos_weight=None, name="no handling")
imb.append(r)
_, r = fit_lgb(best_cols, train, valid, pos_weight=neg_pos,
               name="scale_pos_weight")
imb.append(r)

pos = train[train[TARGET] == 1]
neg = train[train[TARGET] == 0]
neg_keep = neg.sample(n=min(len(neg), len(pos) * 10), random_state=42)
under = pd.concat([pos, neg_keep]).sort_values(TIME_COL)
_, r = fit_lgb(best_cols, under, valid, pos_weight=None,
               name="undersample negatives 10:1")
imb.append(r)

im = pd.DataFrame(imb).round(4)
im.to_csv("reports/week2_imbalance.csv", index=False)
print("\n", im.to_string(index=False))

# ---- 4. Which features matter? --------------------------------------
imp = (pd.DataFrame({"feature": best_cols,
                     "gain": best_model.booster_.feature_importance("gain")})
       .sort_values("gain", ascending=False).head(20))
imp["gain"] = (imp["gain"] / imp["gain"].sum()).round(4)
imp.to_csv("reports/week2_top_features.csv", index=False)
print("\nTop 20 features by gain share:\n", imp.to_string(index=False))
print("\nSaved: reports/week2_ablation.csv, week2_imbalance.csv, week2_top_features.csv")