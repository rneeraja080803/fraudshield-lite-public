
import argparse
import os
import pandas as pd
import lightgbm as lgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils import TARGET, TIME_COL, evaluate, load_data, time_split

parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", default="data")
parser.add_argument("--nrows", type=int, default=None)
args = parser.parse_args()

# ---- 1. Load and look at the data -----------------------------------
df = load_data(args.data_dir, args.nrows)
print("Shape:", df.shape)
print(f"Fraud rate: {df[TARGET].mean():.4%}")
if "ProductCD" in df:
    print(df.groupby("ProductCD")[TARGET].mean().round(4).to_string())

# ---- 2. Time-based split (the key credibility step) -----------------
train, valid, test = time_split(df)
for name, part in [("train", train), ("valid", valid), ("test", test)]:
    print(f"{name:5s}: {len(part):>7d} rows, fraud rate {part[TARGET].mean():.4%}")

drop_cols = [TARGET, "TransactionID", TIME_COL]
features = [c for c in df.columns if c not in drop_cols]
num_cols = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
cat_cols = [c for c in features if c not in num_cols]

results = []

# ---- 3. Baseline A: logistic regression (numeric features only) -----
# Imputer + scaler are fit on TRAIN only (the pipeline does this correctly).
logreg = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, class_weight="balanced"),
)
logreg.fit(train[num_cols], train[TARGET])
p = logreg.predict_proba(valid[num_cols])[:, 1]
results.append(evaluate("Logistic Regression", valid[TARGET], p, threshold=0.5))


# ---- 4. Baseline B: plain LightGBM ----------------------------------
def prep_lgb(frame, categories=None):
    X = frame[features].copy()
    for c in cat_cols:
        X[c] = pd.Categorical(X[c], categories=None if categories is None
                              else categories[c])
    return X


X_train = prep_lgb(train)
cats = {c: X_train[c].cat.categories for c in cat_cols}   # categories from TRAIN
X_valid = prep_lgb(valid, cats)

model = lgb.LGBMClassifier(
    n_estimators=300, learning_rate=0.05, num_leaves=63,
    scale_pos_weight=(1 - train[TARGET].mean()) / train[TARGET].mean(),
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    random_state=42, verbose=-1,
)
model.fit(X_train, train[TARGET])
p = model.predict_proba(X_valid)[:, 1]
results.append(evaluate("LightGBM (raw features)", valid[TARGET], p, threshold=0.5))

# ---- 5. Save the results table for your README ----------------------
out = pd.DataFrame(results).round(4)
os.makedirs("reports", exist_ok=True)
out.to_csv("reports/week1_results.csv", index=False)
print("\nSaved reports/week1_results.csv\n", out.to_string(index=False))