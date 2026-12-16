"""FraudShield Lite - demo web app (Streamlit).

No real transactions are used. The starting points are AVERAGE patterns.
Run locally:   python -m streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
st.set_page_config(page_title="FraudShield Lite", page_icon="🛡️", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load(ROOT / "models" / "fraudshield.joblib")


@st.cache_data
def load_profiles():
    with open(ROOT / "models" / "profiles.json") as f:
        return json.load(f)


FRIENDLY = {
    "TransactionAmt": "Transaction amount", "amt_log": "Transaction amount (log scale)",
    "amt_cents": "Cents part of the amount", "hour": "Hour of day",
    "day_of_week": "Day of week", "ProductCD": "Product code",
    "card6": "Card type (debit/credit)", "card4": "Card network",
    "P_emaildomain": "Purchaser email domain", "R_emaildomain": "Recipient email domain",
    "DeviceInfo": "Device", "DeviceType": "Device type", "addr1": "Billing region",
}


def friendly(name):
    if name in FRIENDLY:
        return FRIENDLY[name]
    if name.startswith("C") and name[1:].isdigit():
        return f"{name} (anonymized count)"
    if name.startswith("V") and name[1:].isdigit():
        return f"{name} (anonymized signal)"
    if name.startswith("D") and name[1:].isdigit():
        return f"{name} (anonymized time gap)"
    if name.startswith("id_"):
        return f"{name} (identity field)"
    if name.startswith("card"):
        return f"{name} (card field)"
    return name


def make_row(values):
    """One-row table in the exact format the model expects."""
    X = pd.DataFrame([{f: values.get(f) for f in features}], columns=features)
    for c in features:
        if c in cat_cols:
            X[c] = pd.Categorical(X[c], categories=categories[c])
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce")
    amt = values.get("TransactionAmt")
    if amt is not None and "amt_log" in features:
        X["amt_log"] = np.log1p(amt)
    if amt is not None and "amt_cents" in features:
        X["amt_cents"] = round((amt * 100) % 100)
    return X


bundle = load_bundle()
model, features = bundle["model"], bundle["features"]
cat_cols, categories = bundle["cat_cols"], bundle["categories"]
threshold = bundle["threshold"]
P = load_profiles()
options = P["options"]

# ---------------------------------------------------------------- header
st.title("🛡️ FraudShield Lite")
st.write("Choose a starting point, change a few details, and the model gives the "
         "payment a fraud score, decides whether to flag it, and explains why.")
st.caption("Demo built on the public IEEE-CIS Fraud Detection dataset. No real "
           "transactions are shown. Not a production system and not financial advice.")

# ------------------------------------------------------- starting point
SCENARIOS = {
    "baseline": "A typical payment",
    "safe": "A safe-looking pattern",
    "risky": "A suspicious pattern",
}
key = st.radio("Start from", list(SCENARIOS), format_func=lambda k: SCENARIOS[k],
               horizontal=True)
base = P["profiles"][key]
st.caption("These starting points are built from statistics of past payments: averages, "
           "or the values most linked to honest or to fraudulent payments. None of them "
           "is a real payment. The model uses about 430 details; the ones you can't "
           "see here stay at the starting point's values.")

# ------------------------------------------------------- editable details
st.subheader("Change the details")
values = dict(base)

c1, c2 = st.columns(2)
if "TransactionAmt" in features:
    values["TransactionAmt"] = c1.number_input(
        "Amount ($)", min_value=0.0, value=float(base["TransactionAmt"] or 50.0),
        step=10.0, key=f"{key}_amt")
if "hour" in features:
    values["hour"] = c2.slider("Hour of day", 0, 23, int(base["hour"] or 12),
                               key=f"{key}_hour")

NOT_GIVEN = "(not provided)"
LABELS = {"ProductCD": "Product code", "card4": "Card network",
          "card6": "Card type", "P_emaildomain": "Purchaser email domain",
          "DeviceType": "Device type"}
cat_inputs = [c for c in LABELS if c in options]
cols = st.columns(max(len(cat_inputs), 1))
for col, c in zip(cols, cat_inputs):
    choices = list(options[c])
    if base.get(c) and base[c] not in choices:
        choices.insert(0, base[c])
    choices.append(NOT_GIVEN)
    default = choices.index(base[c]) if base.get(c) in choices else len(choices) - 1
    picked = col.selectbox(LABELS[c], choices, index=default, key=f"{key}_{c}")
    values[c] = None if picked == NOT_GIVEN else picked

# ----------------------------------------------------------- score + decide
X = make_row(values)
score = float(model.predict_proba(X)[0, 1])
contrib = model.predict(X, pred_contrib=True)[0][:-1]

st.subheader("Result")
m1, m2 = st.columns(2)
m1.metric("Fraud score", f"{score:.1%}")
m2.metric("Flag cutoff", f"{threshold:.1%}")
st.progress(min(score, 1.0))
if score >= threshold:
    st.error("🚩 FLAG FOR REVIEW - the score is above the cutoff, so this payment "
             "needs a closer look.")
else:
    st.success("✅ APPROVE - the score is below the cutoff.")
st.caption("The cutoff comes from a cost analysis: missing a fraud costs more than "
           "a false alarm, so the model flags payments even at modest scores.")

# ----------------------------------------------------------- explanation
st.subheader("Why?")
order = np.argsort(-np.abs(contrib))[:6]
table = pd.DataFrame({
    "Feature": [friendly(features[j]) for j in order],
    "Value": [str(X.iloc[0][features[j]])[:40] for j in order],
    "Effect": ["raises risk" if contrib[j] > 0 else "lowers risk" for j in order],
    "Strength": [round(float(abs(contrib[j])), 2) for j in order],
})
st.table(table)
chart = pd.Series([float(contrib[j]) for j in order],
                  index=[friendly(features[j]) for j in order])
st.bar_chart(chart, horizontal=True)
st.caption("Bars to the right push the score up (more suspicious); bars to the left "
           "push it down. This dataset hides what its C, V, and D columns mean.")

with st.expander("About this project"):
    st.markdown(
        "- **Data:** 590,540 transactions, about 3.5% fraud. Split by time: train on the "
        "oldest 70%, tune on the next 15%, test on the newest 15%.\n"
        "- **Model:** LightGBM. Score (PR-AUC) 0.60 on the validation slice, versus 0.38 "
        "for a simple baseline.\n"
        "- **Cutoff:** chosen by cost on validation data, then checked on the test period.\n"
        "- **This demo:** the starting points are built from statistics, so no real "
        "transaction is shown. Scores here are rougher than on full real payments.\n"
        "- **Limits:** public data, assumed costs, and fraud patterns change over time."
    )
