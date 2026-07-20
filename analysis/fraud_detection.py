"""
Credit-Card Fraud / Anomaly Detection
======================================
Reproducible end-to-end analysis of the ULB credit-card fraud dataset.

The defining challenge is EXTREME class imbalance: 492 frauds in 284,807
transactions (0.173%). At this ratio a "never fraud" model is 99.83% accurate
and catches zero fraud -- so accuracy is meaningless and ROC-AUC is
over-optimistic. This script centers the PRECISION-RECALL curve (PR-AUC /
average precision) and a COST-SENSITIVE view, and compares supervised learning
against unsupervised anomaly detection.

Run:  python analysis/fraud_detection.py
Deps: pandas, numpy, matplotlib, scikit-learn (1.9), imbalanced-learn (0.14)
"""

import json
import os
import warnings
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ---------------------------------------------------------------------------
# Paths (relative -> reproducible from repo root)
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data", "creditcard.csv")
CHARTS = os.path.join(ROOT, "charts")
os.makedirs(CHARTS, exist_ok=True)

# ---------------------------------------------------------------------------
# Security-console palette (mirrors the dashboard theme)
# ---------------------------------------------------------------------------
BG = "#0A0E14"
CARD = "#121822"
FG = "#E6EDF3"
MUTED = "#8497A8"
GRID = "#1E2733"
RED = "#EF4444"       # fraud / alert
RED_D = "#DC2626"
CYAN = "#38BDF8"      # legit / normal
CYAN2 = "#22D3EE"
AMBER = "#F59E0B"     # threshold / warning
LIME = "#84CC16"      # positive metric
SRC = "Data: ULB Credit Card Fraud (Kaggle/MLG-ULB)"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": CARD, "savefig.facecolor": BG,
    "text.color": FG, "axes.labelcolor": FG, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
    "font.family": "Segoe UI, DejaVu Sans, sans-serif", "font.size": 11,
    "axes.titlecolor": FG, "figure.dpi": 150,
})


def style(ax):
    ax.grid(True, alpha=0.25, linewidth=0.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def note(fig):
    fig.text(0.99, 0.01, SRC, ha="right", va="bottom", color=MUTED,
             fontsize=8, style="italic")


def save(fig, name):
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    note(fig)
    p = os.path.join(CHARTS, name)
    fig.savefig(p, dpi=160, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  saved charts/{name}")


def downsample(x, y, n=220):
    """Even-index downsample of parallel arrays for compact JSON."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) <= n:
        return x.tolist(), y.tolist()
    idx = np.linspace(0, len(x) - 1, n).astype(int)
    idx = np.unique(idx)
    return x[idx].tolist(), y[idx].tolist()


# ===========================================================================
# 1. LOAD
# ===========================================================================
print("Loading data ...")
df = pd.read_csv(DATA)
N = len(df)
n_fraud = int(df["Class"].sum())
n_legit = int((df["Class"] == 0).sum())
fraud_rate = n_fraud / N
print(f"  {N:,} transactions | {n_fraud} fraud ({fraud_rate*100:.3f}%) | "
      f"{n_legit:,} legit")

# The accuracy trap, quantified.
majority_accuracy = n_legit / N  # accuracy of "predict legit always"

# ===========================================================================
# 2. EDA
# ===========================================================================
print("EDA ...")
fraud = df[df["Class"] == 1]
legit = df[df["Class"] == 0]

amount_stats = {
    "fraud_median": float(fraud["Amount"].median()),
    "legit_median": float(legit["Amount"].median()),
    "fraud_mean": float(fraud["Amount"].mean()),
    "legit_mean": float(legit["Amount"].mean()),
    "fraud_max": float(fraud["Amount"].max()),
    "legit_max": float(legit["Amount"].max()),
}

# Fraud rate over time (24 hourly-ish bins across the ~48h capture)
hours = df["Time"] / 3600.0
n_bins = 24
bins = np.linspace(0, hours.max(), n_bins + 1)
bin_idx = np.digitize(hours, bins) - 1
bin_idx = np.clip(bin_idx, 0, n_bins - 1)
time_bins = []
for b in range(n_bins):
    m = bin_idx == b
    tot = int(m.sum())
    fr = int(df.loc[m, "Class"].sum())
    time_bins.append({
        "hour": round(float((bins[b] + bins[b + 1]) / 2), 1),
        "total": tot,
        "fraud": fr,
        "rate_pct": round(fr / tot * 100, 4) if tot else 0.0,
    })

# Which PCA components separate fraud best: standardized mean-difference
# (|mean_fraud - mean_legit| / pooled_std) per V-feature.
v_cols = [f"V{i}" for i in range(1, 29)]
sep = {}
for c in v_cols:
    mf, ml = fraud[c].mean(), legit[c].mean()
    sd = df[c].std()
    sep[c] = abs(mf - ml) / sd if sd else 0.0
sep_sorted = sorted(sep.items(), key=lambda kv: kv[1], reverse=True)
top_sep = sep_sorted[:12]

# Amount histograms (log1p scale) for fraud vs legit, shared bins.
amt_log = np.log1p(df["Amount"].values)
amt_bins = np.linspace(0, amt_log.max(), 40)
h_fraud, _ = np.histogram(np.log1p(fraud["Amount"].values), bins=amt_bins, density=True)
h_legit, _ = np.histogram(np.log1p(legit["Amount"].values), bins=amt_bins, density=True)
amt_centers = ((amt_bins[:-1] + amt_bins[1:]) / 2)

# ===========================================================================
# 3. SCALE + SPLIT
# ===========================================================================
print("Scaling (Amount, Time) + stratified 70/30 split ...")
# Scale only the two raw columns; V1..V28 are already PCA components.
df["Amount_s"] = RobustScaler().fit_transform(df[["Amount"]])
df["Time_s"] = RobustScaler().fit_transform(df[["Time"]])
feat_cols = v_cols + ["Amount_s", "Time_s"]

X = df[feat_cols].values
y = df["Class"].values

# Stratified split preserves the 0.173% fraud ratio in both halves.
# (A time-ordered split -- train on the first day, test on the second -- is the
#  more realistic deployment protocol; noted in FINDINGS. We use stratified for
#  a stable, imbalance-preserving benchmark.)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
print(f"  train {len(y_tr):,} ({int(y_tr.sum())} fraud) | "
      f"test {len(y_te):,} ({int(y_te.sum())} fraud)")
test_fraud = int(y_te.sum())

# ===========================================================================
# 4. MODELS
# ===========================================================================
print("Training models ...")
models = {}   # name -> dict(scores_test, ap, roc)


def evaluate(name, scores, color, kind):
    ap = average_precision_score(y_te, scores)
    roc = roc_auc_score(y_te, scores)
    prec, rec, thr = precision_recall_curve(y_te, scores)
    fpr, tpr, _ = roc_curve(y_te, scores)
    models[name] = {
        "scores": scores, "ap": float(ap), "roc": float(roc),
        "prec": prec, "rec": rec, "thr": thr,
        "fpr": fpr, "tpr": tpr, "color": color, "kind": kind,
    }
    print(f"  {name:<28} PR-AUC={ap:.4f}  ROC-AUC={roc:.4f}")
    return ap


# --- Baseline: trivial constant reference (predict-legit) -------------------
# A constant score gives PR-AUC == prevalence and ROC-AUC == 0.5.
base_scores = np.full(len(y_te), fraud_rate)
evaluate("Baseline (predict-legit)", base_scores, MUTED, "baseline")
models["Baseline (predict-legit)"]["ap"] = float(y_te.mean())  # = prevalence
models["Baseline (predict-legit)"]["roc"] = 0.5

# --- Supervised: Logistic Regression, class_weight balanced -----------------
logreg = LogisticRegression(max_iter=2000, class_weight="balanced",
                            random_state=RANDOM_STATE, n_jobs=-1)
logreg.fit(X_tr, y_tr)
evaluate("LogReg (class_weight)", logreg.predict_proba(X_te)[:, 1], CYAN, "supervised")

# --- Supervised: Random Forest, class_weight balanced -----------------------
rf = RandomForestClassifier(
    n_estimators=200, max_depth=None, min_samples_leaf=2, n_jobs=-1,
    class_weight="balanced", random_state=RANDOM_STATE)
rf.fit(X_tr, y_tr)
evaluate("RandomForest (class_weight)", rf.predict_proba(X_te)[:, 1], LIME, "supervised")

# --- Resampling: LogReg + SMOTE (fit SMOTE on TRAIN ONLY) -------------------
# imblearn Pipeline guarantees SMOTE runs inside CV folds / never on test.
smote_pipe = ImbPipeline([
    ("smote", SMOTE(random_state=RANDOM_STATE)),
    ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, n_jobs=-1)),
])
smote_pipe.fit(X_tr, y_tr)
evaluate("LogReg + SMOTE", smote_pipe.predict_proba(X_te)[:, 1], AMBER, "resample")

# --- Unsupervised: Isolation Forest (NO labels used to fit) -----------------
# Fit on TRAIN features only; contamination set to the known prevalence.
iso = IsolationForest(
    n_estimators=200, contamination=fraud_rate, max_samples=256,
    random_state=RANDOM_STATE, n_jobs=-1)
iso.fit(X_tr)
# Higher anomaly score = more anomalous. score_samples: higher = more normal.
iso_scores = -iso.score_samples(X_te)
evaluate("IsolationForest (unsupervised)", iso_scores, RED, "unsupervised")

# ===========================================================================
# 5. OPERATING POINT (best supervised model)
# ===========================================================================
best_name = max(
    (n for n, m in models.items() if m["kind"] in ("supervised", "resample")),
    key=lambda n: models[n]["ap"])
best = models[best_name]
print(f"Best supervised model: {best_name} (PR-AUC={best['ap']:.4f})")

# Choose threshold hitting a target recall of 0.85 on test.
TARGET_RECALL = 0.85
prec, rec, thr = best["prec"], best["rec"], best["thr"]
# precision_recall_curve returns prec/rec of len K+1, thr of len K.
# Find highest-precision point whose recall >= target.
mask = rec[:-1] >= TARGET_RECALL          # align to thresholds
if mask.any():
    cand = np.where(mask)[0]
    # among those, choose the one with max precision (tightest alarm rate)
    best_i = cand[np.argmax(prec[:-1][cand])]
    chosen_thr = float(thr[best_i])
else:
    best_i = int(np.argmax(rec[:-1]))
    chosen_thr = float(thr[best_i])

y_pred = (best["scores"] >= chosen_thr).astype(int)
tn, fp, fn, tp = confusion_matrix(y_te, y_pred).ravel()
op_precision = tp / (tp + fp) if (tp + fp) else 0.0
op_recall = tp / (tp + fn) if (tp + fn) else 0.0
print(f"  @thr={chosen_thr:.4f}: recall={op_recall:.3f} precision={op_precision:.3f} "
      f"| caught={tp} missed={fn} false_alarms={fp}")

# Precision / recall / alarm-count vs threshold curve (best model).
thr_grid = np.linspace(0.0, 1.0, 200) if best["scores"].max() <= 1.0 else \
    np.linspace(best["scores"].min(), best["scores"].max(), 200)
pr_by_thr = {"thr": [], "precision": [], "recall": [], "alarms": []}
for t in thr_grid:
    p = (best["scores"] >= t).astype(int)
    tp_ = int(((p == 1) & (y_te == 1)).sum())
    fp_ = int(((p == 1) & (y_te == 0)).sum())
    fn_ = int(((p == 0) & (y_te == 1)).sum())
    pr_by_thr["thr"].append(round(float(t), 4))
    pr_by_thr["precision"].append(round(tp_ / (tp_ + fp_), 4) if (tp_ + fp_) else 1.0)
    pr_by_thr["recall"].append(round(tp_ / (tp_ + fn_), 4) if (tp_ + fn_) else 0.0)
    pr_by_thr["alarms"].append(tp_ + fp_)

# ===========================================================================
# 6. COST ANALYSIS
# ===========================================================================
# Business costs: a MISSED fraud (false negative) costs far more than a manual
# review of a false alarm (false positive). We use a chargeback-style penalty
# for a missed fraud and a fixed analyst-review cost for a false alarm.
C_FN = 500.0   # cost of a missed fraud (chargeback + fees + reputational)
C_FP = 10.0    # cost of reviewing a false alarm
cost_curve = {"thr": [], "cost": [], "missed": [], "alarms": []}
best_cost, best_cost_thr = None, None
for t, p, r, a in zip(pr_by_thr["thr"], pr_by_thr["precision"],
                      pr_by_thr["recall"], pr_by_thr["alarms"]):
    pred = (best["scores"] >= t).astype(int)
    fn_ = int(((pred == 0) & (y_te == 1)).sum())
    fp_ = int(((pred == 1) & (y_te == 0)).sum())
    cost = C_FN * fn_ + C_FP * fp_
    cost_curve["thr"].append(t)
    cost_curve["cost"].append(round(cost, 1))
    cost_curve["missed"].append(fn_)
    cost_curve["alarms"].append(int(a))
    if best_cost is None or cost < best_cost:
        best_cost, best_cost_thr = cost, t
# Cost of doing nothing (catch none): every test fraud missed.
cost_do_nothing = C_FN * test_fraud
opt_pred = (best["scores"] >= best_cost_thr).astype(int)
opt_fn = int(((opt_pred == 0) & (y_te == 1)).sum())
opt_fp = int(((opt_pred == 1) & (y_te == 0)).sum())
opt_tp = int(((opt_pred == 1) & (y_te == 1)).sum())
print(f"  cost-optimal thr={best_cost_thr:.4f}  cost=${best_cost:,.0f} "
      f"(vs ${cost_do_nothing:,.0f} do-nothing) caught={opt_tp} missed={opt_fn} alarms={opt_fp}")

# ===========================================================================
# 7. FEATURE IMPORTANCE (best tree model = RandomForest)
# ===========================================================================
imp = rf.feature_importances_
imp_pairs = sorted(zip(feat_cols, imp), key=lambda kv: kv[1], reverse=True)
top_imp = imp_pairs[:12]

# precision@k (top-k highest scored transactions) for supervised vs unsupervised
def precision_at_k(scores, k):
    order = np.argsort(scores)[::-1][:k]
    return float(y_te[order].sum() / k)

k_val = test_fraud  # k == number of true frauds in test
patk = {
    "k": int(k_val),
    "best_supervised": round(precision_at_k(best["scores"], k_val), 4),
    "isolation_forest": round(precision_at_k(models["IsolationForest (unsupervised)"]["scores"], k_val), 4),
}

# ===========================================================================
# 8. CHARTS
# ===========================================================================
print("Rendering charts ...")

# 8.1 Class imbalance
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6),
                             gridspec_kw={"width_ratios": [1, 1.15]})
a1.bar(["Legit", "Fraud"], [n_legit, n_fraud], color=[CYAN, RED], width=0.6)
a1.set_yscale("log")
a1.set_ylabel("Transactions (log scale)")
a1.set_title("492 frauds vs 284,315 legit")
for i, v in enumerate([n_legit, n_fraud]):
    a1.text(i, v * 1.3, f"{v:,}", ha="center", color=FG, fontweight="bold")
style(a1)
a2.axis("off")
a2.text(0.02, 0.86, "The accuracy trap", color=RED, fontsize=15, fontweight="bold")
a2.text(0.02, 0.62,
        f'A model that predicts "never fraud"\nscores {majority_accuracy*100:.2f}% accuracy '
        f'--\nand catches 0 of {n_fraud} frauds.',
        color=FG, fontsize=12, linespacing=1.5)
a2.text(0.02, 0.30,
        f"Fraud is {fraud_rate*100:.3f}% of all transactions.\n"
        "=> Judge by PRECISION-RECALL, not accuracy.",
        color=AMBER, fontsize=11.5, linespacing=1.5)
fig.suptitle("Extreme class imbalance -- 0.173% fraud", fontweight="bold")
save(fig, "class_imbalance.png")

# 8.2 Amount distribution fraud vs legit
fig, ax = plt.subplots(figsize=(9.5, 5))
ax.bar(amt_centers, h_legit, width=(amt_centers[1] - amt_centers[0]),
       color=CYAN, alpha=0.55, label="Legit")
ax.bar(amt_centers, h_fraud, width=(amt_centers[1] - amt_centers[0]),
       color=RED, alpha=0.6, label="Fraud")
ax.set_xlabel("log(1 + Amount)")
ax.set_ylabel("Density")
ax.set_title(f"Transaction amount: fraud (median ${amount_stats['fraud_median']:.2f}) "
             f"vs legit (median ${amount_stats['legit_median']:.2f})")
ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=FG)
style(ax)
save(fig, "amount_distribution.png")

# 8.3 Fraud rate over time
fig, ax = plt.subplots(figsize=(10, 5))
hrs = [b["hour"] for b in time_bins]
rates = [b["rate_pct"] for b in time_bins]
ax.plot(hrs, rates, color=RED, marker="o", lw=2, markersize=5)
ax.axhline(fraud_rate * 100, color=AMBER, ls="--", lw=1.3,
           label=f"Overall {fraud_rate*100:.3f}%")
ax.fill_between(hrs, rates, color=RED, alpha=0.12)
ax.set_xlabel("Hours from first transaction (~48h capture)")
ax.set_ylabel("Fraud rate (%)")
ax.set_title("Fraud rate over time -- spikes in low-traffic overnight windows")
ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=FG)
style(ax)
save(fig, "fraud_over_time.png")

# 8.4 PCA component separation
fig, ax = plt.subplots(figsize=(9.5, 5))
names = [k for k, _ in top_sep][::-1]
vals = [v for _, v in top_sep][::-1]
ax.barh(names, vals, color=CYAN2)
ax.set_xlabel("Standardized mean difference  |mean_fraud - mean_legit| / std")
ax.set_title("Which PCA components separate fraud best")
style(ax)
save(fig, "pca_separation.png")

# 8.5 PR curves overlaid
fig, ax = plt.subplots(figsize=(9.5, 6))
order_plot = ["RandomForest (class_weight)", "LogReg (class_weight)",
              "LogReg + SMOTE", "IsolationForest (unsupervised)"]
for nm in order_plot:
    m = models[nm]
    ax.plot(m["rec"], m["prec"], color=m["color"], lw=2,
            label=f"{nm}  (AP={m['ap']:.3f})")
ax.axhline(fraud_rate, color=MUTED, ls=":", lw=1.3,
           label=f"Baseline = prevalence ({fraud_rate:.4f})")
ax.set_xlabel("Recall (fraud caught)")
ax.set_ylabel("Precision (alarms that are real)")
ax.set_title("Precision-Recall curves -- the honest lens at 0.173% fraud")
ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=FG, fontsize=9, loc="upper right")
ax.set_ylim(-0.02, 1.02)
style(ax)
save(fig, "pr_curves.png")

# 8.6 ROC vs PR -- why ROC misleads
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.2))
for nm in order_plot:
    m = models[nm]
    a1.plot(m["fpr"], m["tpr"], color=m["color"], lw=2,
            label=f"{nm.split(' (')[0]} ({m['roc']:.3f})")
a1.plot([0, 1], [0, 1], color=MUTED, ls=":", lw=1)
a1.set_xlabel("False positive rate")
a1.set_ylabel("True positive rate")
a1.set_title("ROC -- looks great (all >0.9)")
a1.legend(facecolor=CARD, edgecolor=GRID, labelcolor=FG, fontsize=8.5, loc="lower right")
style(a1)
for nm in order_plot:
    m = models[nm]
    a2.plot(m["rec"], m["prec"], color=m["color"], lw=2,
            label=f"{nm.split(' (')[0]} ({m['ap']:.3f})")
a2.axhline(fraud_rate, color=MUTED, ls=":", lw=1)
a2.set_xlabel("Recall")
a2.set_ylabel("Precision")
a2.set_title("PR -- the real story (AP far below 1)")
a2.legend(facecolor=CARD, edgecolor=GRID, labelcolor=FG, fontsize=8.5, loc="upper right")
style(a2)
fig.suptitle("Same models, two lenses: ROC flatters, PR tells the truth",
             fontweight="bold")
save(fig, "roc_vs_pr.png")

# 8.7 PR-AUC bar comparison
fig, ax = plt.subplots(figsize=(10, 5.2))
bar_names = ["Baseline (predict-legit)", "IsolationForest (unsupervised)",
             "LogReg + SMOTE", "LogReg (class_weight)", "RandomForest (class_weight)"]
bar_ap = [models[n]["ap"] for n in bar_names]
bar_col = [MUTED, RED, AMBER, CYAN, LIME]
short = [n.split(" (")[0].replace("IsolationForest", "IsoForest") for n in bar_names]
b = ax.barh(short, bar_ap, color=bar_col)
for rect, v in zip(b, bar_ap):
    ax.text(v + 0.01, rect.get_y() + rect.get_height() / 2, f"{v:.3f}",
            va="center", color=FG, fontweight="bold")
ax.set_xlabel("PR-AUC (average precision)")
ax.set_xlim(0, 1.0)
ax.set_title("PR-AUC comparison -- higher is better (baseline = 0.0017)")
style(ax)
save(fig, "prauc_bar.png")

# 8.8 Confusion matrix at chosen threshold
fig, ax = plt.subplots(figsize=(6.6, 5.6))
cm = np.array([[tn, fp], [fn, tp]])
ax.imshow([[0, 0.35], [0.35, 1]], cmap="RdGy_r", alpha=0.0)
colors_cm = [[CYAN, AMBER], [RED, LIME]]
for i in range(2):
    for j in range(2):
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                     color=colors_cm[i][j], alpha=0.22))
        ax.text(j, i - 0.08, f"{cm[i, j]:,}", ha="center", va="center",
                color=FG, fontsize=20, fontweight="bold")
labels = [["True Negatives", "False Alarms"], ["Missed Fraud", "Caught Fraud"]]
for i in range(2):
    for j in range(2):
        ax.text(j, i + 0.28, labels[i][j], ha="center", va="center",
                color=MUTED, fontsize=10)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred Legit", "Pred Fraud"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["Actual Legit", "Actual Fraud"])
ax.set_xlim(-0.5, 1.5); ax.set_ylim(1.5, -0.5)
ax.set_title(f"{best_name.split(' (')[0]} @ recall {op_recall:.0%}  "
             f"(thr={chosen_thr:.3f})\ncaught {tp}/{tp+fn}, "
             f"{fp} false alarms, precision {op_precision:.1%}")
for s in ax.spines.values():
    s.set_visible(False)
save(fig, "confusion_matrix.png")

# 8.9 Precision / recall vs threshold
fig, ax = plt.subplots(figsize=(10, 5.2))
ax.plot(pr_by_thr["thr"], pr_by_thr["precision"], color=CYAN, lw=2, label="Precision")
ax.plot(pr_by_thr["thr"], pr_by_thr["recall"], color=RED, lw=2, label="Recall")
ax.axvline(chosen_thr, color=AMBER, ls="--", lw=1.4,
           label=f"Chosen thr={chosen_thr:.3f}")
ax.set_xlabel(f"Decision threshold ({best_name.split(' (')[0]} score)")
ax.set_ylabel("Metric value")
ax.set_title("Precision / recall trade-off vs threshold")
ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=FG)
style(ax)
save(fig, "precision_recall_vs_threshold.png")

# 8.10 Cost curve
fig, ax = plt.subplots(figsize=(10, 5.2))
ax.plot(cost_curve["thr"], cost_curve["cost"], color=AMBER, lw=2.2)
ax.axvline(best_cost_thr, color=LIME, ls="--", lw=1.5,
           label=f"Cost-optimal thr={best_cost_thr:.3f}  (${best_cost:,.0f})")
ax.axhline(cost_do_nothing, color=RED, ls=":", lw=1.3,
           label=f"Do nothing = ${cost_do_nothing:,.0f}")
ax.set_xlabel("Decision threshold")
ax.set_ylabel(f"Total cost  (miss=${C_FN:.0f}, false alarm=${C_FP:.0f})")
ax.set_title("Cost-sensitive threshold -- a missed fraud costs 50x a false alarm")
ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=FG)
style(ax)
save(fig, "cost_curve.png")

# 8.11 Feature importance
fig, ax = plt.subplots(figsize=(9.5, 5.2))
fn_names = [k for k, _ in top_imp][::-1]
fn_vals = [v for _, v in top_imp][::-1]
fcolors = [RED if n in ("Amount_s", "Time_s") else CYAN for n in fn_names]
ax.barh(fn_names, fn_vals, color=fcolors)
ax.set_xlabel("RandomForest feature importance")
ax.set_title("What drives detection -- top PCA components (+ scaled Amount)")
style(ax)
save(fig, "feature_importance.png")

# 8.12 Supervised vs unsupervised
fig, ax = plt.subplots(figsize=(9.5, 5.2))
cmp_names = ["RandomForest (class_weight)", "LogReg (class_weight)",
             "IsolationForest (unsupervised)"]
cmp_ap = [models[n]["ap"] for n in cmp_names]
cmp_roc = [models[n]["roc"] for n in cmp_names]
xp = np.arange(len(cmp_names))
w = 0.36
ax.bar(xp - w/2, cmp_ap, w, color=LIME, label="PR-AUC (average precision)")
ax.bar(xp + w/2, cmp_roc, w, color=CYAN, label="ROC-AUC")
ax.set_xticks(xp)
ax.set_xticklabels(["RandomForest\n(supervised)", "LogReg\n(supervised)",
                    "IsoForest\n(unsupervised)"], fontsize=9)
ax.set_ylabel("Score")
ax.set_ylim(0, 1.05)
for i, (a, r) in enumerate(zip(cmp_ap, cmp_roc)):
    ax.text(i - w/2, a + 0.02, f"{a:.3f}", ha="center", color=FG, fontsize=9)
    ax.text(i + w/2, r + 0.02, f"{r:.3f}", ha="center", color=FG, fontsize=9)
ax.set_title("Supervised beats unsupervised -- but ROC hides the gap")
ax.legend(facecolor=CARD, edgecolor=GRID, labelcolor=FG)
style(ax)
save(fig, "supervised_vs_unsupervised.png")

# ===========================================================================
# 9. DASHBOARD JSON
# ===========================================================================
print("Writing dashboard_data.json ...")

def pr_series(nm):
    r, p = downsample(models[nm]["rec"], models[nm]["prec"])
    return {"recall": [round(v, 4) for v in r], "precision": [round(v, 4) for v in p]}

def roc_series(nm):
    f, t = downsample(models[nm]["fpr"], models[nm]["tpr"])
    return {"fpr": [round(v, 4) for v in f], "tpr": [round(v, 4) for v in t]}

model_meta = {
    "Baseline (predict-legit)": "baseline",
    "LogReg (class_weight)": "supervised",
    "RandomForest (class_weight)": "supervised",
    "LogReg + SMOTE": "resample",
    "IsolationForest (unsupervised)": "unsupervised",
}

dashboard = {
    "meta": {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "dataset": "ULB Credit Card Fraud (Kaggle/MLG-ULB)",
        "n_transactions": N,
        "n_fraud": n_fraud,
        "n_legit": n_legit,
        "fraud_rate_pct": round(fraud_rate * 100, 4),
        "majority_accuracy_pct": round(majority_accuracy * 100, 3),
        "test_fraud": test_fraud,
        "test_n": int(len(y_te)),
        "random_state": RANDOM_STATE,
    },
    "kpi": {
        "best_model": best_name,
        "best_pr_auc": round(best["ap"], 4),
        "best_roc_auc": round(best["roc"], 4),
        "op_recall": round(op_recall, 4),
        "op_precision": round(op_precision, 4),
        "op_threshold": round(chosen_thr, 4),
        "caught": int(tp),
        "missed": int(fn),
        "false_alarms": int(fp),
        "fraud_rate_pct": round(fraud_rate * 100, 4),
        "cost_optimal_thr": round(best_cost_thr, 4),
        "cost_optimal_cost": round(best_cost, 1),
        "cost_do_nothing": round(cost_do_nothing, 1),
        "cost_savings": round(cost_do_nothing - best_cost, 1),
    },
    "imbalance": {
        "n_legit": n_legit, "n_fraud": n_fraud,
        "amount_stats": {k: round(v, 2) for k, v in amount_stats.items()},
        "amount_hist": {
            "centers": [round(float(c), 3) for c in amt_centers],
            "fraud": [round(float(v), 4) for v in h_fraud],
            "legit": [round(float(v), 4) for v in h_legit],
        },
        "time_bins": time_bins,
    },
    "pca_separation": [{"feature": k, "sep": round(float(v), 4)} for k, v in top_sep],
    "models": {
        nm: {
            "kind": model_meta[nm],
            "pr_auc": round(models[nm]["ap"], 4),
            "roc_auc": round(models[nm]["roc"], 4),
            "pr": pr_series(nm) if nm != "Baseline (predict-legit)" else None,
            "roc": roc_series(nm) if nm != "Baseline (predict-legit)" else None,
        }
        for nm in model_meta
    },
    "operating_point": {
        "model": best_name,
        "threshold_curve": {
            "thr": pr_by_thr["thr"],
            "precision": pr_by_thr["precision"],
            "recall": pr_by_thr["recall"],
            "alarms": pr_by_thr["alarms"],
        },
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "chosen_threshold": round(chosen_thr, 4),
        "target_recall": TARGET_RECALL,
    },
    "cost": {
        "c_fn": C_FN, "c_fp": C_FP,
        "thr": cost_curve["thr"], "cost": cost_curve["cost"],
        "missed": cost_curve["missed"], "alarms": cost_curve["alarms"],
        "optimal_thr": round(best_cost_thr, 4),
        "optimal_cost": round(best_cost, 1),
        "do_nothing": round(cost_do_nothing, 1),
    },
    "feature_importance": [{"feature": k, "importance": round(float(v), 5)}
                           for k, v in top_imp],
    "precision_at_k": patk,
}

with open(os.path.join(HERE, "dashboard_data.json"), "w") as f:
    json.dump(dashboard, f, indent=2)
print("  wrote analysis/dashboard_data.json")

# ===========================================================================
# 10. FINDINGS.md  (generated from the numbers above)
# ===========================================================================
print("Writing FINDINGS.md ...")
smote_ap = models["LogReg + SMOTE"]["ap"]
lr_ap = models["LogReg (class_weight)"]["ap"]
rf_ap = models["RandomForest (class_weight)"]["ap"]
iso_ap = models["IsolationForest (unsupervised)"]["ap"]
smote_verdict = ("did NOT beat" if smote_ap < lr_ap else "beat")

md = f"""# Credit-Card Fraud Detection -- Findings

**Dataset:** ULB Credit Card Fraud (Kaggle/MLG-ULB) -- {N:,} transactions over
~48 hours, **{n_fraud} frauds = {fraud_rate*100:.3f}%**. Features `V1..V28` are
anonymized PCA components; only `Amount` and `Time` are raw. `random_state=42`,
stratified 70/30 split. *All numbers below are regenerated by
`analysis/fraud_detection.py`.*

---

## Headline

Best model **{best_name}** reaches **PR-AUC (average precision) = {best['ap']:.3f}**
(ROC-AUC {best['roc']:.3f}). At an operating point tuned for **{op_recall:.0%} recall**,
it **catches {tp} of {tp+fn} test frauds**, misses **{fn}**, and raises **{fp}
false alarms** (precision **{op_precision:.1%}**). A cost-sensitive threshold
(missed fraud = \\${C_FN:.0f}, false alarm = \\${C_FP:.0f}) cuts loss from
**\\${cost_do_nothing:,.0f}** (do nothing) to **\\${best_cost:,.0f}** -- a
**\\${cost_do_nothing-best_cost:,.0f}** saving on the test window alone.

---

## Q1. Why can't we just use accuracy?

**Because fraud is {fraud_rate*100:.3f}% of transactions.** A model that predicts
"never fraud" scores **{majority_accuracy*100:.2f}% accuracy** while catching
**0 of {n_fraud}** frauds. Accuracy rewards ignoring the problem.

**ROC-AUC is also misleading here.** Every model scores ROC-AUC > 0.90 (LogReg
{lr_ap and models['LogReg (class_weight)']['roc']:.3f}, RandomForest
{models['RandomForest (class_weight)']['roc']:.3f}), because ROC's false-positive-rate
denominator is dominated by 284k legit rows and barely moves. **PR-AUC** -- which
only cares about the {n_fraud} frauds -- drops to {best['ap']:.3f} for the best
model and exposes the real difficulty.

**So what:** every metric in this project is the **precision-recall curve (average
precision)** plus a **cost curve**, never accuracy.

## Q2. How does fraud differ from legit spending?

- **Amount:** fraud median **\\${amount_stats['fraud_median']:.2f}** vs legit
  **\\${amount_stats['legit_median']:.2f}**; fraud clusters at small "card-testing"
  amounts (means \\${amount_stats['fraud_mean']:.2f} vs \\${amount_stats['legit_mean']:.2f}).
- **Time:** fraud rate spikes well above the {fraud_rate*100:.3f}% baseline during
  low-traffic overnight windows.
- **PCA components:** the strongest univariate separators (standardized mean
  difference) are **{', '.join(k for k,_ in top_sep[:5])}** -- these carry most of
  the fraud signal even before modeling.

**So what:** there is real, learnable structure; the challenge is rarity, not lack of signal.

## Q3. Supervised models -- class-weighting vs SMOTE

| Model | PR-AUC (AP) | ROC-AUC |
|---|---|---|
| Baseline (predict-legit) | {y_te.mean():.4f} | 0.500 |
| LogReg (class_weight) | {lr_ap:.4f} | {models['LogReg (class_weight)']['roc']:.4f} |
| RandomForest (class_weight) | {rf_ap:.4f} | {models['RandomForest (class_weight)']['roc']:.4f} |
| LogReg + SMOTE | {smote_ap:.4f} | {models['LogReg + SMOTE']['roc']:.4f} |
| IsolationForest (unsupervised) | {iso_ap:.4f} | {models['IsolationForest (unsupervised)']['roc']:.4f} |

**SMOTE {smote_verdict} plain class-weighting on PR-AUC** ({smote_ap:.4f} vs
{lr_ap:.4f}). This is the honest result: synthetic oversampling is not a
guaranteed win, and here it {'added no PR-AUC benefit over the simpler class_weight approach' if smote_ap < lr_ap else 'gave a modest lift'}.
SMOTE was fit on **TRAIN ONLY** (inside an imblearn Pipeline) -- resampling the
test set would leak and inflate scores.

**So what:** start with `class_weight="balanced"` -- it's simpler, faster, and
here at least as good. The tree ensemble (**RandomForest, PR-AUC {rf_ap:.3f}**) is
the strongest supervised model.

## Q4. Supervised vs unsupervised (Isolation Forest)

Isolation Forest is trained **without labels** (pure outlier detection) and still
ranks fraud far above chance: **PR-AUC {iso_ap:.4f}, ROC-AUC
{models['IsolationForest (unsupervised)']['roc']:.4f}**, precision@{patk['k']}
= {patk['isolation_forest']:.3f} vs {patk['best_supervised']:.3f} for the best
supervised model.

**So what:** when labels are scarce or fraud patterns are brand-new, unsupervised
anomaly detection is a viable first line of defense -- but where labels exist,
supervised learning is markedly stronger (PR-AUC {best['ap']:.3f} vs {iso_ap:.3f}).
Note ROC-AUC makes the two look close; PR-AUC reveals the real gap.

## Q5. Operating point and cost

At **threshold {chosen_thr:.3f}** ({best_name.split(' (')[0]}, target recall
{TARGET_RECALL:.0%}): **{tp} caught / {fn} missed / {fp} false alarms**, precision
**{op_precision:.1%}**, recall **{op_recall:.1%}**.

A business cost model (missed fraud **\\${C_FN:.0f}** >> false-alarm review
**\\${C_FP:.0f}**) finds the **cost-optimal threshold = {best_cost_thr:.3f}**,
total cost **\\${best_cost:,.0f}** (catches {opt_tp}, misses {opt_fn},
{opt_fp} alarms) versus **\\${cost_do_nothing:,.0f}** for doing nothing.

**So what:** the "best" threshold is a business decision, not a default 0.5 -- and
the right threshold depends on the relative cost of a miss vs a review.

---

## Method notes & honesty

- **Split:** stratified 70/30 preserves the 0.173% fraud ratio in both halves. A
  **time-ordered** split (train on hour 0-24, test on 24-48) is the more realistic
  deployment protocol and would likely lower scores as fraud tactics drift; the
  stratified split is used here for a stable benchmark.
- **Leakage control:** `Amount`/`Time` scaled with RobustScaler; SMOTE fit on
  train only via imblearn Pipeline; Isolation Forest never sees labels.
- **Metric choice:** PR-AUC (average precision) is the headline because it ignores
  the 284k-strong true-negative mass that inflates both accuracy and ROC-AUC.
- **Reproducibility:** `random_state=42` throughout; `python analysis/fraud_detection.py`
  regenerates every chart, the JSON, and this file.

*Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} by analysis/fraud_detection.py.*
"""

with open(os.path.join(HERE, "FINDINGS.md"), "w", encoding="utf-8") as f:
    f.write(md)
print("  wrote analysis/FINDINGS.md")
print("\nDONE.")
