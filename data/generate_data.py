"""
Generates a realistic synthetic dataset simulating:
- Customer credit accounts
- Monthly transactions (payments, purchases, fees)
- A general ledger (GL) extract for reconciliation
- Delinquency / default labels for risk modeling

All data is synthetic — no real customer or bank data is used.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

DATA_DIR = Path(__file__).resolve().parent

np.random.seed(42)

N_ACCOUNTS = 2000
N_MONTHS = 12
START_DATE = datetime(2025, 1, 1)

# ---------- 1. Accounts (credit card / loan portfolio) ----------
segments = ["Consumer Card", "Small Business Card", "Personal Loan"]
regions = ["Mumbai", "Chennai", "Gurugram", "Hyderabad", "Gandhinagar"]

accounts = pd.DataFrame({
    "account_id": [f"ACC{100000+i}" for i in range(N_ACCOUNTS)],
    "segment": np.random.choice(segments, N_ACCOUNTS, p=[0.6, 0.25, 0.15]),
    "region": np.random.choice(regions, N_ACCOUNTS),
    "credit_limit": np.round(np.random.uniform(20000, 500000, N_ACCOUNTS), -2),
    "open_date": [START_DATE - timedelta(days=int(np.random.uniform(30, 1800))) for _ in range(N_ACCOUNTS)],
    "fico_proxy_score": np.clip(np.random.normal(680, 70, N_ACCOUNTS), 300, 900).round(0),
})

# Risk drivers: lower score + higher utilization -> higher PD
base_pd = (900 - accounts["fico_proxy_score"]) / 900 * 0.35
accounts["base_pd"] = base_pd.clip(0.01, 0.6)

# ---------- 2. Monthly account performance (utilization, payments, delinquency) ----------
rows = []
for _, acc in accounts.iterrows():
    balance = acc["credit_limit"] * np.random.uniform(0.1, 0.6)
    dpd_bucket = 0  # days past due bucket: 0, 30, 60, 90+
    for m in range(N_MONTHS):
        month_date = START_DATE + pd.DateOffset(months=m)
        utilization = np.clip(balance / acc["credit_limit"], 0, 1.5)
        monthly_pd = np.clip(acc["base_pd"] * (1 + utilization * 0.5), 0.005, 0.8)

        missed_payment = np.random.rand() < monthly_pd
        if missed_payment:
            dpd_bucket = min(dpd_bucket + 30, 120)
        else:
            dpd_bucket = max(dpd_bucket - 30, 0)

        purchases = np.random.gamma(2, balance * 0.08 + 500)
        payment = purchases * np.random.uniform(0.3, 1.1) if not missed_payment else 0
        fee = 500 if dpd_bucket > 0 else 0
        balance = max(balance + purchases - payment + fee, 0)

        rows.append({
            "account_id": acc["account_id"],
            "month": month_date.strftime("%Y-%m-01"),
            "segment": acc["segment"],
            "region": acc["region"],
            "credit_limit": acc["credit_limit"],
            "ending_balance": round(balance, 2),
            "utilization": round(min(balance / acc["credit_limit"], 2), 4),
            "purchases": round(purchases, 2),
            "payment": round(payment, 2),
            "fee_charged": fee,
            "dpd_bucket": dpd_bucket,
            "is_delinquent_30plus": int(dpd_bucket >= 30),
            "is_default_90plus": int(dpd_bucket >= 90),
        })

performance = pd.DataFrame(rows)

# ---------- 3. GL extract for reconciliation (intentionally includes a few breaks) ----------
gl_rows = []
for month, grp in performance.groupby("month"):
    total_fees_sub = grp["fee_charged"].sum()
    total_purchases_sub = grp["purchases"].sum()
    # introduce small, realistic reconciliation breaks in ~5% of months
    break_factor = np.random.choice([1.0, 1.0, 1.0, 1.0, 1.0002, 0.9995])
    gl_rows.append({
        "month": month,
        "gl_fee_income": round(total_fees_sub * break_factor, 2),
        "gl_interest_income": round(grp["ending_balance"].sum() * 0.015, 2),
        "subledger_fee_income": round(total_fees_sub, 2),
        "subledger_purchase_volume": round(total_purchases_sub, 2),
    })
gl_extract = pd.DataFrame(gl_rows)
gl_extract["fee_income_break"] = (gl_extract["gl_fee_income"] - gl_extract["subledger_fee_income"]).round(2)

# ---------- Save ----------
DATA_DIR.mkdir(parents=True, exist_ok=True)
accounts.drop(columns=["base_pd"]).to_csv(DATA_DIR / "accounts.csv", index=False)
performance.to_csv(DATA_DIR / "monthly_performance.csv", index=False)
gl_extract.to_csv(DATA_DIR / "gl_reconciliation.csv", index=False)

print("Accounts:", accounts.shape)
print("Performance rows:", performance.shape)
print("GL months:", gl_extract.shape)
print("\nSample delinquency rate:", performance["is_delinquent_30plus"].mean().round(4))
print("Sample default rate:", performance["is_default_90plus"].mean().round(4))
print("\nGL breaks (non-zero):")
print(gl_extract[gl_extract["fee_income_break"].abs() > 0.01][["month", "fee_income_break"]])
