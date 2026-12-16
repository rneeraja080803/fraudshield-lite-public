"""Week 3: choose the best cutoff by COST, explain decisions with SHAP, save the model.

Run from the project root:
    python src\\decision.py --nrows 200000     (quick test)
    python src\\decision.py                    (full data)
"""
import argparse
import os
import warnings

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")                      # draw charts to files, no pop-up window
import matplotlib.pyplot as plt

from features import TIME_FEATURES, add_basic_features
from utils import TARGET, TIME_COL, load_data, time_split

warnings.filterwarnings("ignore", message="Constructing a Categorical")
warnings.filterwarnings("ignore", message="LightGBM binary classifier")

# ---- The business assumptions (you can change these two numbers) -------
FALSE_ALARM_COST = 25.0  # $ cost of wrongly flagging an honest transaction (review + upset customer)
# A MISSED fraud costs the actual transaction amount (money we lose).

parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", default="data")
parser.add_argument("--nrows", type=int, default=None)
args = parser.parse_args()
for folder in ["models", "reports"]:
    os.makedirs(folder, exist_ok=True)

# ---- 1. Load data, add simple time/amount clues, split by time ---------
df = load_data(args.data_dir, args.nrows)
df = df.sort_values(TIME_COL).reset_index(drop=True)
df = add_basic_features(df)
train, valid, test = time_split(df)
print(f"train {len(train)}  valid {len(valid)}  test {len(test)}")

drop_cols = [TARGET, "TransactionID", TIME_COL]
features = [c for c in df.columns if c not in drop_cols]
cat_cols = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]


def to_lgb(frame, cats=None):
    X = frame[features].copy()
    for c in cat_cols:
        X[c] = pd.Categorical(X[c], categories=None if cats is None else cats[c])
    return X


# ---- 2. Train the final model (no class weighting: it scored best) -----
X_train = to_lgb(train)
cats = {c: X_train[c].cat.categories for c in cat_cols}
X_valid, X_test = to_lgb(valid, cats), to_lgb(test, cats)

model = lgb.LGBMClassifier(
    n_estimators=300, learning_rate=0.05, num_leaves=63,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    random_state=42, verbose=-1,
)
model.fit(X_train, train[TARGET])
p_valid = model.predict_proba(X_valid)[:, 1]
p_test = model.predict_proba(X_test)[:, 1]


# ---- 3. Pick the cutoff that loses the least money ---------------------
def total_cost(threshold, y, p, amount, fa_cost=FALSE_ALARM_COST):
    flagged = p >= threshold
    missed_fraud = (y == 1) & ~flagged
    false_alarms = (y == 0) & flagged
    return amount[missed_fraud].sum() + fa_cost * false_alarms.sum()


thresholds = np.arange(0.002, 1.0, 0.002)
yv, av = valid[TARGET].to_numpy(), valid["TransactionAmt"].to_numpy()
costs = [total_cost(t, yv, p_valid, av) for t in thresholds]
best_t = float(thresholds[int(np.argmin(costs))])   # chosen on VALID only
print(f"\nBest cutoff (chosen on validation data): {best_t:.3f}")
if best_t <= thresholds[0] + 1e-9:
    print("WARNING: best cutoff is at the edge of the search range; widen it.")

plt.figure(figsize=(7, 4))
plt.plot(thresholds, costs)
plt.axvline(best_t, color="red", linestyle="--", label=f"best cutoff = {best_t:.3f}")
plt.axvline(0.5, color="gray", linestyle=":", label="default cutoff = 0.50")
plt.xlabel("Cutoff (flag if fraud probability is above this)")
plt.ylabel("Total cost on validation data ($)")
plt.title("Cost at different cutoffs")
plt.legend()
plt.tight_layout()
plt.savefig("reports/cost_curve.png", dpi=150)
plt.close()

# ---- 4. FIRST look at the test data: compare strategies ----------------
yt, at = test[TARGET].to_numpy(), test["TransactionAmt"].to_numpy()
rows = []
for name, t in [("Approve everything", 2.0),        # cutoff above 1 = flag nothing
                ("Default cutoff 0.50", 0.5),
                (f"Tuned cutoff {best_t:.3f}", best_t)]:
    flagged = p_test >= t
    rows.append({
        "strategy": name,
        "frauds_caught": int(((yt == 1) & flagged).sum()),
        "frauds_total": int((yt == 1).sum()),
        "false_alarms": int(((yt == 0) & flagged).sum()),
        "total_cost_$": round(total_cost(t, yt, p_test, at)),
    })
res = pd.DataFrame(rows)
base_cost = res.loc[0, "total_cost_$"]
res["saved_vs_approve_all_%"] = ((1 - res["total_cost_$"] / base_cost) * 100).round(1)
res.to_csv("reports/week3_cost_results.csv", index=False)
print("\n=== TEST RESULTS (cost in $) ===")
print(res.to_string(index=False))

# ---- 4b. How much does the answer depend on the $ assumption? ---------
sens = []
for fa in [5, 25, 100]:
    cs = [total_cost(t, yv, p_valid, av, fa) for t in thresholds]
    t_best = float(thresholds[int(np.argmin(cs))])
    flagged = p_test >= t_best
    cost_t = total_cost(t_best, yt, p_test, at, fa)
    cost_none = total_cost(2.0, yt, p_test, at, fa)
    sens.append({"false_alarm_cost_$": fa, "best_cutoff": round(t_best, 3),
                 "frauds_caught": int(((yt == 1) & flagged).sum()),
                 "false_alarms": int(((yt == 0) & flagged).sum()),
                 "share_of_transactions_flagged_%": round(flagged.mean() * 100, 1),
                 "saved_vs_approve_all_%": round((1 - cost_t / cost_none) * 100, 1)})
sens = pd.DataFrame(sens)
sens.to_csv("reports/week3_sensitivity.csv", index=False)
print("\n=== WHAT IF A FALSE ALARM COSTS MORE OR LESS? ===")
print(sens.to_string(index=False))

# ---- 5. Explain decisions with SHAP -----------------------------------
explainer = shap.TreeExplainer(model)


def shap_matrix(X):
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    return sv[:, :, 1] if sv.ndim == 3 else sv


# 5a. Global picture: which features matter most overall
X_sample = X_test.sample(n=min(3000, len(X_test)), random_state=42)
plt.figure()
shap.summary_plot(shap_matrix(X_sample), X_sample, plot_type="bar",
                  max_display=15, show=False)
plt.tight_layout()
plt.savefig("reports/shap_summary.png", dpi=150)
plt.close()

# 5b. Individual decisions: the 5 highest-risk flagged transactions
flagged_idx = np.where(p_test >= best_t)[0]
top_idx = flagged_idx[np.argsort(-p_test[flagged_idx])][:5]
sv_top = shap_matrix(X_test.iloc[top_idx])
reasons = []
print("\n=== WHY WERE THESE TRANSACTIONS FLAGGED? ===")
for k, i in enumerate(top_idx):
    order = np.argsort(-np.abs(sv_top[k]))[:5]
    print(f"\nTransaction {int(test.iloc[i]['TransactionID'])} | "
          f"fraud score {p_test[i]:.2f} | amount ${test.iloc[i]['TransactionAmt']:.2f} | "
          f"actually fraud: {bool(yt[i])}")
    for j in order:
        direction = "raises risk" if sv_top[k][j] > 0 else "lowers risk"
        value = X_test.iloc[i][features[j]]
        if isinstance(value, (float, np.floating)) and not pd.isna(value):
            value = round(float(value), 2)
        print(f"   - {features[j]} = {value}  ({direction})")
        reasons.append({"TransactionID": int(test.iloc[i]["TransactionID"]),
                        "score": round(float(p_test[i]), 3), "feature": features[j],
                        "value": str(value), "effect": direction})
pd.DataFrame(reasons).to_csv("reports/example_explanations.csv", index=False)

# ---- 6. Save the model and a small sample file for the web app --------
joblib.dump({"model": model, "features": features, "cat_cols": cat_cols,
             "categories": cats, "threshold": best_t,
             "false_alarm_cost": FALSE_ALARM_COST}, "models/fraudshield.joblib")

fraud = test[test[TARGET] == 1]
normal = test[test[TARGET] == 0]
sample = pd.concat([fraud.sample(n=min(50, len(fraud)), random_state=1),
                    normal.sample(n=min(150, len(normal)), random_state=1)])
sample[["TransactionID", TARGET] + features].to_csv(
    "models/sample_transactions.csv", index=False)

print("\nSaved: models/fraudshield.joblib, models/sample_transactions.csv")
print("Saved: reports/week3_cost_results.csv, week3_sensitivity.csv, cost_curve.png, shap_summary.png, "
      "example_explanations.csv")
