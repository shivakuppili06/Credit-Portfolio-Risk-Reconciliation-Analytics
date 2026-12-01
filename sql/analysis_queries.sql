-- ============================================================
-- Credit Portfolio Analytics & Reconciliation — SQL Queries
-- Run against accounts.csv / monthly_performance.csv / gl_reconciliation.csv
-- loaded into SQLite (see load_to_sqlite.py) or any RDBMS.
-- ============================================================

-- 1. Portfolio delinquency & default rate by segment and month
SELECT
    segment,
    month,
    COUNT(*) AS accounts,
    ROUND(AVG(is_delinquent_30plus) * 100, 2) AS delinquency_rate_pct,
    ROUND(AVG(is_default_90plus) * 100, 2) AS default_rate_pct,
    ROUND(AVG(utilization) * 100, 2) AS avg_utilization_pct
FROM monthly_performance
GROUP BY segment, month
ORDER BY segment, month;

-- 2. Regional risk concentration (highest-risk regions this quarter)
SELECT
    mp.region,
    COUNT(DISTINCT mp.account_id) AS accounts,
    ROUND(AVG(mp.is_delinquent_30plus) * 100, 2) AS delinquency_rate_pct,
    ROUND(SUM(mp.ending_balance), 2) AS total_exposure
FROM monthly_performance mp
JOIN accounts a USING (account_id)
WHERE mp.month >= '2025-10-01'
GROUP BY mp.region
ORDER BY delinquency_rate_pct DESC;

-- 3. Account Reconciliation Policy (ARP) style check:
--    Flag months where GL fee income doesn't tie to the sub-ledger
--    (break threshold > 0 cents = investigate & report, per ARP/ARS)
SELECT
    month,
    gl_fee_income,
    subledger_fee_income,
    fee_income_break,
    CASE
        WHEN ABS(fee_income_break) > 0 THEN 'BREAK - INVESTIGATE'
        ELSE 'TIED OUT'
    END AS recon_status
FROM gl_reconciliation
ORDER BY ABS(fee_income_break) DESC;

-- 4. Month-over-month variance in interest income (for tax/true-up style analysis)
SELECT
    month,
    gl_interest_income,
    LAG(gl_interest_income) OVER (ORDER BY month) AS prior_month_interest,
    ROUND(
        gl_interest_income - LAG(gl_interest_income) OVER (ORDER BY month), 2
    ) AS mom_variance,
    ROUND(
        100.0 * (gl_interest_income - LAG(gl_interest_income) OVER (ORDER BY month))
        / NULLIF(LAG(gl_interest_income) OVER (ORDER BY month), 0), 2
    ) AS mom_variance_pct
FROM gl_reconciliation
ORDER BY month;

-- 5. High-risk accounts for collections prioritization (early warning indicator)
SELECT
    account_id,
    segment,
    region,
    dpd_bucket,
    utilization,
    ending_balance
FROM monthly_performance
WHERE month = (SELECT MAX(month) FROM monthly_performance)
  AND dpd_bucket >= 30
ORDER BY dpd_bucket DESC, ending_balance DESC
LIMIT 50;

-- 6. Vintage-style analysis: delinquency rate by account tenure band
SELECT
    CASE
        WHEN julianday('2025-12-01') - julianday(open_date) < 180 THEN '0-6 months'
        WHEN julianday('2025-12-01') - julianday(open_date) < 365 THEN '6-12 months'
        WHEN julianday('2025-12-01') - julianday(open_date) < 730 THEN '1-2 years'
        ELSE '2+ years'
    END AS tenure_band,
    COUNT(DISTINCT a.account_id) AS accounts,
    ROUND(AVG(mp.is_delinquent_30plus) * 100, 2) AS delinquency_rate_pct
FROM accounts a
JOIN monthly_performance mp USING (account_id)
WHERE mp.month = '2025-12-01'
GROUP BY tenure_band
ORDER BY delinquency_rate_pct DESC;
