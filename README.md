# FraudShield Lite

Fraud detection on the public IEEE-CIS dataset: a LightGBM model, a decision cutoff chosen by cost, per-payment explanations, and a Streamlit demo.

**Live demo:** (link added after deployment)
*(Hosted on Render's free plan. If nobody has visited for about 15 minutes, the first load can take up to a minute while the app wakes up.)*

## What it does

Pick a starting point (a typical payment, a safe-looking pattern, or a suspicious pattern), change a few details such as the amount, hour, product, card, email domain, and device, and the app shows:

- a **fraud score**,
- a decision: **approve** or **flag for review**,
- the **top reasons** behind the score.

The starting points are built from aggregate statistics of past payments (averages, and the values most linked to honest or to fraudulent payments). **No real transaction is included or shown.** The model uses about 430 details; the ones not shown in the app stay at the starting point's values, so scores in the demo are rougher than on full real payments.

## Data and setup

- IEEE-CIS Fraud Detection, a Kaggle competition hosted by the IEEE Computational Intelligence Society: 590,540 transactions, about 3.5% fraud.
- **Split by time, not randomly:** oldest 70% to train, next 15% to validate and tune, newest 15% held out as a test set. This avoids leaking future information into training.
- The competition data is **not** included in this repository, and the competition rules do not allow redistributing it. It is used here for non-commercial, educational purposes.

## Results

All PR-AUC numbers below are on the **validation** slice. The **test** slice was used only for the cost results at the end.

PR-AUC is the main metric because fraud is rare (accuracy would be misleading).

### Baselines

| Model | PR-AUC | Recall at 90% precision |
|---|---|---|
| Logistic regression (numeric features) | 0.385 | 0.081 |
| LightGBM, fraud class weighted | 0.560 | 0.265 |

### Which features help? (LightGBM, no class weighting)

| Feature set | PR-AUC | Recall at 90% precision |
|---|---|---|
| A. Original columns | 0.592 | 0.304 |
| B. + time/amount features | **0.597** | 0.303 |
| C. + customer behavior features | 0.593 | 0.312 |

The extra behavior features did not help on top of the existing columns, so the final model uses set B. It is simpler and does not need a customer history.

### How to handle class imbalance? (feature set C)

| Method | PR-AUC |
|---|---|
| No handling | **0.593** |
| Class weighting | 0.563 |
| Undersample normal transactions | 0.583 |

Doing nothing worked best, so the final model uses no weighting. Most of the improvement over the first LightGBM baseline (0.560) came from dropping the weighting, not from new features.

### Choosing the cutoff by cost

Assumptions (adjustable in `src/decision.py`): a missed fraud costs the transaction amount, and a false alarm costs $25 (review time plus an upset customer). The cutoff was chosen on validation data (0.078), then applied once to the held-out test slice.

![Cost at different cutoffs](reports/cost_curve.png)

| Strategy (test slice) | Frauds caught | False alarms | Cost | Saved vs approve-all |
|---|---|---|---|---|
| Approve everything | 0 of 3,083 | 0 | $469,609 | baseline |
| Default cutoff 0.50 | 997 | 260 | $370,603 | 21.1% |
| **Tuned cutoff 0.078** | **1,883** | 3,520 | **$275,251** | **41.4%** |

How sensitive is this to the false-alarm cost?

| False alarm costs | Best cutoff | Share of transactions flagged | Saved vs approve-all |
|---|---|---|---|
| $5 | 0.024 | 17.7% | 66.6% |
| $25 | 0.078 | 6.1% | 41.4% |
| $100 | 0.318 | 2.0% | 18.5% |

Tuning beats both the default cutoff and approving everything under all three assumptions. These savings are simulated and depend on the assumed costs.

### Explanations

![Feature importance](reports/shap_summary.png)

Per-payment reasons come from LightGBM's built-in SHAP-style contributions. This dataset hides what its `C`, `V`, and `D` columns mean, so many reasons appear as anonymized codes.

## Limitations

- Public, anonymized data and assumed costs; this is a demo, not a production system.
- The 0.078 cutoff flags about 6% of transactions, which assumes a team that can review that many.
- The demo's starting points are constructed from statistics, not real payments. A "suspicious pattern" scoring high is expected by construction; the held-out test above is the real measure (about 6 in 10 frauds caught).
- Fraud patterns change over time. Savings on the newest slice (41%) were lower than on an earlier partial run, which is why the time-based split matters.
- Explanations show what the model relies on, not proof of what causes fraud.

## Project structure

```
app.py                      Streamlit demo app
requirements.txt            Libraries for deployment
src/baseline.py             Baseline models
src/features.py             Feature engineering
src/experiments.py          Ablation and imbalance experiments
src/decision.py             Cost-based cutoff, explanations, saves the model
src/makeappfiles.py         Builds the demo starting points (models/profiles.json)
src/utils.py                Data loading, time split, metrics
models/fraudshield.joblib   Trained model
models/profiles.json        Demo starting points (aggregate statistics only)
reports/                    Result tables and charts
```

## Run it yourself

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

To retrain, download `train_transaction.csv` and `train_identity.csv` from the Kaggle competition into `data/`, run `python src/decision.py`, then `python src/makeappfiles.py`.

## Tools

Python, pandas, scikit-learn, LightGBM, Streamlit, Render.
