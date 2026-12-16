"""Shared helpers: data loading, time-based split, metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve)

TARGET = "isFraud"
TIME_COL = "TransactionDT"


def load_data(data_dir="data", nrows=None):
    """Load IEEE-CIS transaction + identity tables and merge them."""
    tx = pd.read_csv(f"{data_dir}/train_transaction.csv", nrows=nrows)
    try:
        ident = pd.read_csv(f"{data_dir}/train_identity.csv")
        df = tx.merge(ident, on="TransactionID", how="left")
    except FileNotFoundError:
        df = tx
    return df


def time_split(df, train_frac=0.70, valid_frac=0.15):
    """Split by TIME (oldest -> newest), never randomly.
    Train on the past, validate on the near future, keep the latest
    slice as a final test set you only touch at the very end."""
    df = df.sort_values(TIME_COL).reset_index(drop=True)
    n = len(df)
    i1 = int(n * train_frac)
    i2 = int(n * (train_frac + valid_frac))
    return df.iloc[:i1].copy(), df.iloc[i1:i2].copy(), df.iloc[i2:].copy()


def recall_at_precision(y_true, y_score, target_precision=0.90):
    """Best recall achievable while keeping precision >= target."""
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    ok = prec >= target_precision
    return float(rec[ok].max()) if ok.any() else 0.0


def evaluate(name, y_true, y_score, threshold=0.5):
    """Print the metrics that matter for rare-event problems."""
    pr_auc = average_precision_score(y_true, y_score)
    r_at_p = recall_at_precision(y_true, y_score, 0.90)
    pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    print(f"\n=== {name} ===")
    print(f"PR-AUC:                 {pr_auc:.4f}")
    print(f"Recall @ 90% precision: {r_at_p:.4f}")
    print(f"Confusion @ {threshold}: TN={tn} FP={fp} FN={fn} TP={tp}")
    return {"model": name, "pr_auc": pr_auc, "recall_at_90_precision": r_at_p}