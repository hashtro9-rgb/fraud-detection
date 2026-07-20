# Credit-Card Fraud Detection — Finding 0.17% Needles in 285,000 Haystacks

Fraud detection is the extreme end of the imbalanced-classification problem: in this dataset of **284,807 real card transactions, only 492 are fraud — 0.173%.** At that ratio, accuracy is a lie (a model that predicts "never fraud" is 99.83% accurate and catches nothing), and even ROC-AUC is over-optimistic. This project centers the metrics that actually matter — **precision-recall and cost** — and pits supervised learning against unsupervised anomaly detection.

### 🛡️ [**→ Open the live interactive dashboard**](https://hashtro9-rgb.github.io/fraud-detection/)

[![Fraud Watch security console dashboard](dashboard_preview.png)](https://hashtro9-rgb.github.io/fraud-detection/)

*A dark "security console" dashboard — no-scroll, **6 tabs / 12 charts** (Imbalance · Models · Operating Point · Anomaly Detection · Drivers · Diagnostics). Red = fraud, cyan = legit. A live threshold slider re-computes the confusion matrix and cost in real time. Built with Chart.js. Click the image to explore it live.*

---

## TL;DR — the results

- **The accuracy trap, quantified:** predicting "never fraud" scores 99.83% accuracy and catches zero fraud — which is exactly why everything is judged on **PR-AUC (average precision)**, not accuracy or ROC-AUC.
- **Best model — Random Forest, PR-AUC 0.822** (vs. logistic regression 0.704). Every model posted a flattering ROC-AUC above 0.94; PR-AUC is what exposed the real gap.
- **At the chosen operating point** (85% target recall): **caught 126 of 148 frauds, missed 22, with 297 false alarms** — precision 29.8%.
- **Cost-optimal threshold** (a missed fraud costs $500, a false-alarm review $10): **$61,970 saved** vs. doing nothing, on the test window — catching 125 frauds with only 53 alarms.
- **Two honest negative results:** SMOTE oversampling did *not* beat simple class-weighting (0.708 vs. 0.704 — a tie), and unsupervised Isolation Forest (PR-AUC 0.19) trailed the supervised models badly — a gap ROC-AUC completely hid.

## Model comparison (stratified 70/30 test, higher PR-AUC is better)

| Model | PR-AUC (avg precision) | ROC-AUC |
|---|---:|---:|
| Trivial "never fraud" | 0.002 | 0.500 |
| Logistic Regression (class-weighted) | 0.704 | 0.968 |
| Logistic Regression + SMOTE | 0.708 | 0.966 |
| **Random Forest (class-weighted) — best** | **0.822** | 0.957 |
| Isolation Forest (unsupervised) | 0.193 | 0.944 |

Note how ROC-AUC ranks Isolation Forest (0.944) as nearly as good as Random Forest (0.957), while PR-AUC reveals it is 4× worse at the actual task. That contrast is the whole point.

---

## The procedure

### 1. Confront the imbalance
492 frauds in 284,807 transactions (0.173%). State the accuracy trap up front — it dictates every downstream choice. The features are `V1`–`V28` (already PCA-anonymized for privacy), plus raw `Time` and `Amount`, which are scaled.

### 2. Explore how fraud differs
Fraud skews toward small "card-testing" amounts and clusters in specific low-traffic time windows; a handful of the PCA components separate fraud from legitimate transactions cleanly.

### 3. Model both ways
- **Supervised:** logistic regression and a random forest, both with `class_weight="balanced"`.
- **Resampling comparison:** the same model with **SMOTE** (fit on the training fold only — never the test set) to test whether synthetic oversampling helps. It didn't, meaningfully.
- **Unsupervised anomaly detection:** an **Isolation Forest** trained with *no labels*, to see how far you get finding outliers blind.

### 4. Evaluate for imbalance and cost
The **precision-recall curve and PR-AUC** are the headline; ROC-AUC is reported but flagged as over-optimistic. A **precision/recall-vs-threshold** view and a **confusion matrix at the chosen operating point** show the real tradeoff, and a **cost curve** (missed-fraud cost vs. false-alarm cost) finds the business-optimal threshold rather than the arbitrary 0.5 default.

### 5. Interpret
Feature-importance highlights which PCA components (and `Amount`) drive the detection, and the supervised-vs-unsupervised comparison makes the case for labels when you have them.

---

## Selected charts

| The accuracy trap | PR curves (models) | Cost-optimal threshold |
|---|---|---|
| ![imbalance](charts/class_imbalance.png) | ![pr curves](charts/pr_curves.png) | ![cost](charts/cost_curve.png) |

All 12 figures are in [`charts/`](charts/); the full narrative is in **[analysis/FINDINGS.md](analysis/FINDINGS.md)**.

## Get the data & reproduce

The 144 MB transaction file exceeds GitHub's file limit, so it isn't committed. Fetch it once:

```bash
cd data
curl -L -o creditcard.csv https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
cd ..

pip install -r requirements.txt
python analysis/fraud_detection.py
```

The script runs top-to-bottom (`random_state=42`): loads the data, runs EDA, trains all models, evaluates on PR-AUC / cost / threshold, saves 12 charts, dumps `analysis/dashboard_data.json`, and generates `analysis/FINDINGS.md`.

## Structure

```
fraud-detection/
├── README.md
├── index.html                    # dark "security console" dashboard (6 tabs, Chart.js CDN)
├── dashboard_preview.png         # dashboard hero screenshot
├── requirements.txt
├── data/                         # creditcard.csv fetched separately (see above)
├── analysis/
│   ├── fraud_detection.py        # one reproducible pipeline
│   ├── FINDINGS.md               # generated by the script
│   └── dashboard_data.json       # generated by the script
└── charts/                       # 12 PNGs, generated
```

## Skills demonstrated
Extreme class-imbalance handling · precision-recall / PR-AUC evaluation (and why ROC-AUC misleads here) · cost-sensitive threshold optimization · class-weighting vs. SMOTE resampling (with leakage-safe fitting) · unsupervised anomaly detection (Isolation Forest) · supervised-vs-unsupervised comparison · interactive dashboard design (Chart.js).

## Future work
A time-ordered split (train on the first 24 hours, test on the next 24) is the more realistic deployment protocol and would likely lower scores as fraud tactics drift; gradient boosting (XGBoost/LightGBM) and a probability-calibration layer would be natural next steps.

---

*Data: [Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud) (Machine Learning Group, ULB). Licensed MIT © 2026 Gabriel Alegre Caña.*
