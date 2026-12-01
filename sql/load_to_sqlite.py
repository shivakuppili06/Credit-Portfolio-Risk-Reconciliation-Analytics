"""Loads the generated CSVs into a local SQLite DB and runs analysis_queries.sql
to verify every query executes correctly against the schema."""
from pathlib import Path
import re
import sqlite3
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "portfolio.db"
SQL_PATH = BASE_DIR / "sql" / "analysis_queries.sql"

conn = sqlite3.connect(DB_PATH)

accounts = pd.read_csv(DATA_DIR / "accounts.csv")
performance = pd.read_csv(DATA_DIR / "monthly_performance.csv")
gl = pd.read_csv(DATA_DIR / "gl_reconciliation.csv")

accounts.to_sql("accounts", conn, if_exists="replace", index=False)
performance.to_sql("monthly_performance", conn, if_exists="replace", index=False)
gl.to_sql("gl_reconciliation", conn, if_exists="replace", index=False)

print("Tables loaded:", conn.execute(
    "SELECT name FROM sqlite_master WHERE type='table'").fetchall())

# Strip SQL comments first, then split and run each query from the .sql file
with open(SQL_PATH, encoding="utf-8") as f:
    sql_text = f.read()

cleaned_sql = re.sub(r"^\s*--.*$", "", sql_text, flags=re.MULTILINE)
queries = [q.strip() for q in cleaned_sql.split(";") if q.strip()]

import sys

failed = False
for i, q in enumerate(queries, 1):
    try:
        df = pd.read_sql_query(q, conn)
        print(f"\n--- Query {i} OK — {len(df)} rows ---")
        print(df.head(3).to_string(index=False))
    except Exception as e:
        failed = True
        print(f"\n--- Query {i} FAILED: {e} ---")

conn.close()
print("\nDB saved at:", DB_PATH)
if failed:
    sys.exit(1)
