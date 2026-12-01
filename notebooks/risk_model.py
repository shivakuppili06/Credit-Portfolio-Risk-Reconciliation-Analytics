"""
Probability-of-Default (PD) style early-warning model.
Trains a Logistic Regression + Random Forest on account-month features
to predict 30+ DPD delinquency NEXT month (early warning indicator),
then evaluates and saves feature importance / model performance plots.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

perf = pd.read_csv(DATA_DIR / "monthly_performance.csv")
acc = pd.read_csv(DATA_DIR / "accounts.csv")

df = perf.merge(acc[["account_id", "fico_proxy_score"]], on="account_id")
df = df.sort_values(["account_id", "month"])

# Target: will this account be 30+ DPD NEXT month? (early warning indicator)
df["next_month_delinquent"] = df.groupby("account_id")["is_delinquent_30plus"].shift(-1)
df = df.dropna(subset=["next_month_delinquent"])

features = ["utilization", "purchases", "payment", "fee_charged",
            "dpd_bucket", "fico_proxy_score", "credit_limit", "ending_balance"]
X = df[features]
y = df["next_month_delinquent"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# --- Logistic Regression (interpretable PD model) ---
logit = LogisticRegression(max_iter=1000, class_weight="balanced")
logit.fit(X_train_s, y_train)
logit_proba = logit.predict_proba(X_test_s)[:, 1]
logit_auc = roc_auc_score(y_test, logit_proba)

# --- Random Forest (benchmark / non-linear comparison) ---
rf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42, class_weight="balanced")
rf.fit(X_train, y_train)
rf_proba = rf.predict_proba(X_test)[:, 1]
rf_auc = roc_auc_score(y_test, rf_proba)

print("=" * 60)
print(f"Logistic Regression AUC: {logit_auc:.4f}")
print(f"Random Forest AUC:       {rf_auc:.4f}")
print("=" * 60)

print("\nLogistic Regression coefficients (standardized features):")
for feat, coef in sorted(zip(features, logit.coef_[0]), key=lambda x: -abs(x[1])):
    print(f"  {feat:20s} {coef:+.4f}")

print("\nRandom Forest feature importance:")
for feat, imp in sorted(zip(features, rf.feature_importances_), key=lambda x: -x[1]):
    print(f"  {feat:20s} {imp:.4f}")

# Classification report at a 0.3 threshold (favor recall for early warning)
rf_pred = (rf_proba >= 0.3).astype(int)
print("\nRandom Forest classification report (threshold=0.3):")
print(classification_report(y_test, rf_pred, digits=3))

# ---------- Plots ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# ROC curve
fpr_l, tpr_l, _ = roc_curve(y_test, logit_proba)
fpr_r, tpr_r, _ = roc_curve(y_test, rf_proba)
axes[0].plot(fpr_l, tpr_l, label=f"Logistic Regression (AUC={logit_auc:.3f})")
axes[0].plot(fpr_r, tpr_r, label=f"Random Forest (AUC={rf_auc:.3f})")
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.3)
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("Early-Warning Model ROC Curve")
axes[0].legend()

# Feature importance
imp_df = pd.DataFrame({"feature": features, "importance": rf.feature_importances_}).sort_values("importance")
axes[1].barh(imp_df["feature"], imp_df["importance"], color="#2c5f8a")
axes[1].set_title("Random Forest Feature Importance")
axes[1].set_xlabel("Importance")

plt.tight_layout()
plt.savefig(REPORTS_DIR / "model_performance.png", dpi=150)
print("\nSaved plot: reports/model_performance.png")

# Save scored accounts for the dashboard
df["pd_score_rf"] = rf.predict_proba(X)[:, 1]
scored = df[["account_id", "month", "segment", "region", "utilization",
             "dpd_bucket", "pd_score_rf", "next_month_delinquent"]]
scored.to_csv(REPORTS_DIR / "scored_accounts.csv", index=False)
print("Saved scored accounts: reports/scored_accounts.csv")
