"""
=============================================================
PROJECT 4: Machine Learning — Customer Churn Prediction
=============================================================
Goal: Build a classification model to predict which customers
will churn. Perform feature engineering, preprocessing, and
evaluation using ROC-AUC, precision, recall, and F1-score.
Identify key churn drivers with feature importance analysis.
=============================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score,
    f1_score, ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. GENERATE SYNTHETIC CUSTOMER DATASET
# ─────────────────────────────────────────────
# Realistic telecom-style churn dataset.
# Features are correlated with churn probability
# in a way that mirrors real business logic.

np.random.seed(99)
N = 5000

df = pd.DataFrame({
    # Demographics
    "Age":             np.random.randint(18, 75, N),
    "Gender":          np.random.choice(["Male","Female"], N),
    "SeniorCitizen":   np.random.choice([0, 1], N, p=[0.84, 0.16]),

    # Service usage
    "Tenure_months":   np.random.exponential(scale=24, size=N).clip(1, 72).astype(int),
    "MonthlyCharges":  np.random.normal(65, 30, N).clip(20, 120).round(2),
    "NumProducts":     np.random.choice([1, 2, 3, 4], N, p=[0.25, 0.40, 0.25, 0.10]),
    "HasInternetSvc":  np.random.choice([0, 1], N, p=[0.22, 0.78]),
    "HasPhoneSvc":     np.random.choice([0, 1], N, p=[0.10, 0.90]),
    "StreamingTV":     np.random.choice([0, 1], N, p=[0.50, 0.50]),

    # Contract & billing
    "Contract":        np.random.choice(["Month-to-month","One year","Two year"],
                                         N, p=[0.55, 0.25, 0.20]),
    "PaymentMethod":   np.random.choice(["Electronic check","Mailed check",
                                          "Bank transfer","Credit card"], N),
    "PaperlessBilling":np.random.choice([0, 1], N, p=[0.41, 0.59]),

    # Support signals
    "NumSupportCalls": np.random.poisson(1.2, N).clip(0, 10),
    "NumComplaints":   np.random.poisson(0.5, N).clip(0, 5),

    # Satisfaction
    "SatisfactionScore": np.random.choice([1,2,3,4,5], N, p=[0.06,0.12,0.25,0.35,0.22]),
})

# ── Derive churn probability based on real business drivers ──
# High monthly charge + short tenure + many complaints → more likely to churn.
churn_score = (
    - 0.04 * df["Tenure_months"]
    + 0.008 * df["MonthlyCharges"]
    + 0.18  * df["NumComplaints"]
    + 0.10  * df["NumSupportCalls"]
    - 0.20  * df["SatisfactionScore"]
    + 0.30  * (df["Contract"] == "Month-to-month").astype(int)
    - 0.20  * (df["Contract"] == "Two year").astype(int)
    + 0.05  * df["SeniorCitizen"]
    - 0.05  * df["NumProducts"]
    + np.random.normal(0, 0.3, N)
)
churn_prob = 1 / (1 + np.exp(-churn_score))  # sigmoid squash to (0,1)
df["Churn"] = (churn_prob > 0.55).astype(int)

print("✅ Dataset created:", df.shape)
print(f"   Churn rate: {df['Churn'].mean():.2%}")
print(df.dtypes)

# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────
# Create new derived features that capture patterns
# not directly available in raw columns.

# Total charges over the customer's lifetime
df["TotalCharges"] = df["MonthlyCharges"] * df["Tenure_months"]

# Charge per product — proxy for value-for-money perception
df["ChargePerProduct"] = df["MonthlyCharges"] / df["NumProducts"]

# Engagement score: # of active services bundled
df["EngagementScore"] = (df["HasInternetSvc"] + df["HasPhoneSvc"] + df["StreamingTV"])

# Complaint intensity relative to tenure
df["ComplaintsPerMonth"] = (df["NumComplaints"] / df["Tenure_months"]).round(4)

# Is long-term customer (>24 months)?
df["IsLongTerm"] = (df["Tenure_months"] > 24).astype(int)

print("\n🔧 Engineered features:")
print(df[["TotalCharges","ChargePerProduct","EngagementScore",
          "ComplaintsPerMonth","IsLongTerm"]].describe())

# ─────────────────────────────────────────────
# 3. PREPROCESSING
# ─────────────────────────────────────────────
# Encode categorical variables and scale numeric ones.

# Label-encode binary categories
le = LabelEncoder()
df["Gender_enc"]  = le.fit_transform(df["Gender"])
df["Contract_enc"]= le.fit_transform(df["Contract"])       # 0=Month-to-month, etc.
df["Payment_enc"] = le.fit_transform(df["PaymentMethod"])

# Select final feature set
feature_cols = [
    "Age","SeniorCitizen","Tenure_months","MonthlyCharges","TotalCharges",
    "NumProducts","HasInternetSvc","HasPhoneSvc","StreamingTV",
    "PaperlessBilling","NumSupportCalls","NumComplaints","SatisfactionScore",
    "ChargePerProduct","EngagementScore","ComplaintsPerMonth","IsLongTerm",
    "Gender_enc","Contract_enc","Payment_enc",
]

X = df[feature_cols]
y = df["Churn"]

print(f"\n📐 Feature matrix shape: {X.shape}")
print(f"   Class balance — Churn=1: {y.sum()} | Churn=0: {(y==0).sum()}")

# Train / test split (stratified to preserve class ratio)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# ─────────────────────────────────────────────
# 4. MODEL TRAINING
# ─────────────────────────────────────────────
# Train three classifiers; compare them side by side.
# Using sklearn Pipelines so scaling + imputing is clean.

models = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("clf",     LogisticRegression(max_iter=500, random_state=42)),
    ]),
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf",     RandomForestClassifier(n_estimators=200, max_depth=10,
                                            random_state=42, n_jobs=-1)),
    ]),
    "Gradient Boosting": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf",     GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                                max_depth=4, random_state=42)),
    ]),
}

results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    y_pred  = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_proba)
    f1      = f1_score(y_test, y_pred)
    cv_roc  = cross_val_score(pipe, X_train, y_train, cv=cv,
                               scoring="roc_auc", n_jobs=-1).mean()

    results[name] = {
        "model": pipe, "y_pred": y_pred, "y_proba": y_proba,
        "roc_auc": roc_auc, "f1": f1, "cv_roc": cv_roc,
    }

    print(f"\n{'─'*55}")
    print(f"🤖 {name}")
    print(f"   ROC-AUC : {roc_auc:.4f}   |   CV ROC-AUC: {cv_roc:.4f}")
    print(f"   F1 Score: {f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=["No Churn","Churn"]))

# ─────────────────────────────────────────────
# 5. FEATURE IMPORTANCE (Best Model)
# ─────────────────────────────────────────────
# Extract feature importances from the best tree model.
# This tells the business WHICH factors drive churn most.

best_name = max(results, key=lambda k: results[k]["roc_auc"])
print(f"\n🏆 Best model: {best_name}  (ROC-AUC={results[best_name]['roc_auc']:.4f})")

best_pipe  = results[best_name]["model"]
clf_step   = best_pipe.named_steps["clf"]

# Logistic Regression uses coef_, tree models use feature_importances_
if hasattr(clf_step, "feature_importances_"):
    importance_vals = clf_step.feature_importances_
else:
    importance_vals = np.abs(clf_step.coef_[0])

importances = pd.Series(importance_vals, index=feature_cols)
importances = importances.sort_values(ascending=False).head(12)

print("\n🔑 Top 12 churn drivers:")
print(importances.round(4))

# ─────────────────────────────────────────────
# 6. VISUALIZATION
# ─────────────────────────────────────────────
fig = plt.figure(figsize=(20, 16), facecolor="#0c0c14")
fig.suptitle("ML — CUSTOMER CHURN PREDICTION REPORT",
             fontsize=19, color="white", fontweight="bold", y=0.98)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.5, wspace=0.38)

BG, P1, P2, P3 = "#131320", "#a78bfa", "#34d399", "#fb923c"

def dark(ax, title):
    ax.set_facecolor(BG)
    ax.set_title(title, color="white", fontsize=10, fontweight="bold", pad=7)
    ax.tick_params(colors="#a0a0b0", labelsize=8)
    for sp in ax.spines.values(): sp.set_edgecolor("#1e1e30")

# Panel 1: ROC curves for all 3 models
ax1 = fig.add_subplot(gs[0, :2])
pal = [P1, P2, P3]
for (name, res), color in zip(results.items(), pal):
    fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
    ax1.plot(fpr, tpr, color=color, lw=2.2,
             label=f"{name}  (AUC={res['roc_auc']:.3f})")
ax1.plot([0,1],[0,1], "w--", lw=1, alpha=0.4, label="Random baseline")
ax1.set_xlabel("False Positive Rate", color="#a0a0b0")
ax1.set_ylabel("True Positive Rate",  color="#a0a0b0")
ax1.legend(facecolor=BG, edgecolor="#1e1e30", labelcolor="white", fontsize=9)
dark(ax1, "📈 ROC Curves — All Models")

# Panel 2: Precision-Recall curve (best model)
ax2 = fig.add_subplot(gs[0, 2])
prec, rec, _ = precision_recall_curve(y_test, results[best_name]["y_proba"])
ap = average_precision_score(y_test, results[best_name]["y_proba"])
ax2.plot(rec, prec, color=P1, lw=2.2)
ax2.fill_between(rec, prec, alpha=0.12, color=P1)
ax2.set_xlabel("Recall",    color="#a0a0b0")
ax2.set_ylabel("Precision", color="#a0a0b0")
ax2.set_title(f"PR Curve — {best_name}\n(AP={ap:.3f})",
              color="white", fontsize=9, fontweight="bold", pad=7)
ax2.set_facecolor(BG)
ax2.tick_params(colors="#a0a0b0", labelsize=8)
for sp in ax2.spines.values(): sp.set_edgecolor("#1e1e30")

# Panel 3: Confusion matrix (best model)
ax3 = fig.add_subplot(gs[1, 0])
cm = confusion_matrix(y_test, results[best_name]["y_pred"])
disp = ConfusionMatrixDisplay(cm, display_labels=["No Churn","Churn"])
disp.plot(ax=ax3, colorbar=False, cmap="Blues")
ax3.set_title(f"Confusion Matrix — {best_name}",
              color="white", fontsize=9, fontweight="bold", pad=7)
ax3.set_facecolor(BG)
ax3.tick_params(colors="white", labelsize=8)
ax3.xaxis.label.set_color("white"); ax3.yaxis.label.set_color("white")

# Panel 4: Feature importance (horizontal bar)
ax4 = fig.add_subplot(gs[1, 1:])
bar_colors = [P1 if v >= importances.quantile(0.75) else P2 for v in importances.values]
ax4.barh(importances.index[::-1], importances.values[::-1],
         color=bar_colors[::-1], edgecolor="none", height=0.65)
ax4.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:.3f}"))
dark(ax4, f"🔑 Top 12 Churn Drivers — {best_name}")

# Panel 5: Model comparison bar chart
ax5 = fig.add_subplot(gs[2, 0])
names_short = ["LR","RF","GB"]
rocs   = [results[n]["roc_auc"] for n in results]
f1s    = [results[n]["f1"]      for n in results]
cv_rocs= [results[n]["cv_roc"]  for n in results]
x = np.arange(3); w = 0.28
ax5.bar(x - w, rocs,    width=w, color=P1,       edgecolor="none", label="ROC-AUC")
ax5.bar(x,     f1s,     width=w, color=P2,       edgecolor="none", label="F1 Score")
ax5.bar(x + w, cv_rocs, width=w, color=P3,       edgecolor="none", label="CV ROC-AUC")
ax5.set_xticks(x); ax5.set_xticklabels(names_short, color="white")
ax5.set_ylim(0, 1.05)
ax5.legend(facecolor=BG, edgecolor="#1e1e30", labelcolor="white", fontsize=7)
dark(ax5, "🏆 Model Comparison")

# Panel 6: Churn rate by tenure bucket
ax6 = fig.add_subplot(gs[2, 1])
df["TenureBucket"] = pd.cut(df["Tenure_months"],
                             bins=[0,6,12,24,48,72],
                             labels=["0–6m","6–12m","12–24m","24–48m","48–72m"])
churn_by_tenure = df.groupby("TenureBucket", observed=True)["Churn"].mean() * 100
ax6.bar(churn_by_tenure.index, churn_by_tenure.values,
        color=[P1,P2,P3,"#60a5fa","#f472b6"], edgecolor="none", width=0.6)
ax6.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:.0f}%"))
for i, v in enumerate(churn_by_tenure.values):
    ax6.text(i, v+0.5, f"{v:.1f}%", ha="center", color="white", fontsize=8)
dark(ax6, "📉 Churn Rate by Tenure")

# Panel 7: Churn rate by contract type
ax7 = fig.add_subplot(gs[2, 2])
churn_by_contract = df.groupby("Contract")["Churn"].mean() * 100
ax7.bar(churn_by_contract.index, churn_by_contract.values,
        color=[P1, P2, P3], edgecolor="none", width=0.5)
ax7.set_xticklabels(churn_by_contract.index, rotation=12, ha="right", fontsize=7, color="white")
ax7.yaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:.0f}%"))
dark(ax7, "📋 Churn Rate by Contract")

plt.savefig("project4_churn_prediction.png",
            dpi=150, bbox_inches="tight", facecolor="#0c0c14")
print("\n✅ Churn prediction report saved → project4_churn_prediction.png")
plt.close()
