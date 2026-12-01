"""
Credit Portfolio Risk & Reconciliation Dashboard
Run: streamlit run dashboard/app.py
"""
from pathlib import Path
import streamlit as st
import pandas as pd
import sqlite3
import plotly.express as px

st.set_page_config(page_title="Credit Portfolio Risk Dashboard", layout="wide")

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "portfolio.db"
SCORED_PATH = BASE_DIR / "reports" / "scored_accounts.csv"
PLOT_PATH = BASE_DIR / "reports" / "model_performance.png"

if not DB_PATH.exists():
    st.error("Database not found at data/portfolio.db. Run `python sql/load_to_sqlite.py` first.")
    st.stop()

with sqlite3.connect(DB_PATH) as conn:
    perf = pd.read_sql_query("SELECT * FROM monthly_performance", conn)
    gl = pd.read_sql_query("SELECT * FROM gl_reconciliation", conn)
    accounts = pd.read_sql_query("SELECT * FROM accounts", conn)

try:
    scored = pd.read_csv(SCORED_PATH)
except FileNotFoundError:
    scored = None

st.title("Credit Portfolio Risk & Reconciliation Dashboard")
st.caption("Synthetic data — demonstrates portfolio monitoring, GL reconciliation, and an early-warning PD model.")

tab1, tab2, tab3 = st.tabs(["Portfolio Performance", "GL Reconciliation", "Early-Warning Model"])

with tab1:
    col1, col2 = st.columns(2)
    segment_filter = col1.multiselect("Segment", perf["segment"].unique(), default=list(perf["segment"].unique()))
    region_filter = col2.multiselect("Region", perf["region"].unique(), default=list(perf["region"].unique()))

    filtered = perf[perf["segment"].isin(segment_filter) & perf["region"].isin(region_filter)]

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    latest_month = filtered["month"].max()
    latest = filtered[filtered["month"] == latest_month]
    kpi1.metric("Accounts (latest month)", f"{latest['account_id'].nunique():,}")
    kpi2.metric("Delinquency Rate (30+ DPD)", f"{latest['is_delinquent_30plus'].mean()*100:.2f}%")
    kpi3.metric("Avg Utilization", f"{latest['utilization'].mean()*100:.1f}%")
    kpi4.metric("Total Exposure", f"₹{latest['ending_balance'].sum():,.0f}")

    trend = filtered.groupby("month").agg(
        delinquency_rate=("is_delinquent_30plus", "mean"),
        default_rate=("is_default_90plus", "mean"),
        avg_utilization=("utilization", "mean"),
    ).reset_index()
    trend["delinquency_rate"] *= 100
    trend["default_rate"] *= 100
    trend["avg_utilization"] *= 100

    fig1 = px.line(trend, x="month", y=["delinquency_rate", "default_rate"],
                    title="Delinquency & Default Rate Trend (%)", markers=True)
    st.plotly_chart(fig1, use_container_width=True)

    seg_risk = filtered[filtered["month"] == latest_month].groupby("segment").agg(
        delinquency_rate=("is_delinquent_30plus", "mean"),
        exposure=("ending_balance", "sum"),
    ).reset_index()
    seg_risk["delinquency_rate"] *= 100

    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(seg_risk, x="segment", y="delinquency_rate",
                            title="Delinquency Rate by Segment (%)"), use_container_width=True)
    c2.plotly_chart(px.pie(seg_risk, names="segment", values="exposure",
                            title="Exposure Distribution by Segment"), use_container_width=True)

with tab2:
    st.subheader("Account Reconciliation (ARP/ARS style check)")
    gl_display = gl.copy()
    gl_display["recon_status"] = gl_display["fee_income_break"].abs().apply(
        lambda x: "⚠️ BREAK - Investigate" if x > 0 else "✅ Tied Out")
    st.dataframe(gl_display[["month", "gl_fee_income", "subledger_fee_income",
                              "fee_income_break", "recon_status"]], use_container_width=True)

    breaks = gl_display[gl_display["fee_income_break"].abs() > 0]
    if len(breaks):
        st.warning(f"{len(breaks)} month(s) with unreconciled breaks requiring investigation.")
    else:
        st.success("All months tied out.")

    fig2 = px.line(gl, x="month", y="gl_interest_income", title="Monthly Interest Income (GL)", markers=True)
    st.plotly_chart(fig2, use_container_width=True)

with tab3:
    st.subheader("Next-Month Delinquency Early-Warning Model")
    st.markdown("""
    Logistic Regression + Random Forest trained on account-month features
    (utilization, DPD bucket, FICO-proxy score, payment behavior) to flag
    accounts likely to roll into 30+ DPD **next month** — an early warning
    indicator for collections prioritization.
    """)
    if scored is not None:
        latest_scored = scored[scored["month"] == scored["month"].max()]
        high_risk = latest_scored.sort_values("pd_score_rf", ascending=False).head(20)
        st.markdown("**Top 20 highest-risk accounts (next-month PD score):**")
        st.dataframe(high_risk[["account_id", "segment", "region", "utilization",
                                 "dpd_bucket", "pd_score_rf"]], use_container_width=True)

        st.image(str(PLOT_PATH), caption="ROC Curve & Feature Importance")
    else:
        st.info("Run notebooks/risk_model.py first to generate scored_accounts.csv")
