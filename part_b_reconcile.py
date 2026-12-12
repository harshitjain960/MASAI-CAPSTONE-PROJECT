import os
import time
import json
import sqlite3
import pandas as pd
import numpy as np


def sqlite_round(values, digits=2):
    """Match SQLite ROUND(x, digits): ties are rounded away from zero."""
    scale = 10 ** digits
    numeric = pd.to_numeric(values, errors="coerce")
    return np.sign(numeric) * np.floor(np.abs(numeric) * scale + 0.5) / scale

def reconcile():
    os.makedirs("outputs", exist_ok=True)
    db_path = "data/care.db"
    
    if not os.path.exists(db_path):
        print("Database not found. Please run build_db.py first.")
        return

    conn = sqlite3.connect(db_path)
    
    # Check ticket columns dynamically to use urgency instead of priority
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(tickets);")
    t_cols = [r[1] for r in cursor.fetchall()]
    prio_col = "urgency" if "urgency" in t_cols else ("priority" if "priority" in t_cols else "category")
    prio_val = "urgent" if prio_col == "urgency" else "High"
    
    # Check subscriber columns
    cursor.execute("PRAGMA table_info(subscribers);")
    s_cols = [r[1] for r in cursor.fetchall()]
    
    contract_expr = "s.contract" if "contract" in s_cols else "'Month-to-Month' AS contract"
    tenure_expr = "s.tenure_months" if "tenure_months" in s_cols else "CAST((julianday('now') - julianday(s.signup_date))/30 AS INT) AS tenure_months"
    monthly_expr = "s.monthly_charges_inr" if "monthly_charges_inr" in s_cols else "p.monthly_fee_inr AS monthly_charges_inr"
    calls_expr = "s.support_calls_30d" if "support_calls_30d" in s_cols else "COALESCE(t.tickets_90d, 0) AS support_calls_30d"
    autopay_expr = "s.autopay" if "autopay" in s_cols else "0 AS autopay"
    reason_expr = "s.cancellation_reason" if "cancellation_reason" in s_cols else "'' AS cancellation_reason"
    offer_expr = "s.retention_offer_declined" if "retention_offer_declined" in s_cols else "0 AS retention_offer_declined"
    churned_expr = "s.churned" if "churned" in s_cols else "(CASE WHEN s.status = 'cancelled' THEN 1 ELSE 0 END) AS churned"

    q09_sql = f"""
    WITH TicketStats AS (
        SELECT subscriber_id, COUNT(*) AS tickets_90d, ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours
        FROM tickets GROUP BY subscriber_id
    ),
    HighPrioStats AS (
        SELECT subscriber_id, COUNT(*) AS high_priority_tickets
        FROM tickets WHERE {prio_col} = '{prio_val}' GROUP BY subscriber_id
    ),
    OctUsage AS (
        SELECT subscriber_id, data_used_gb AS usage_oct_gb FROM monthly_usage WHERE month = '2026-10'
    ),
    SepUsage AS (
        SELECT subscriber_id, data_used_gb AS usage_sep_gb FROM monthly_usage WHERE month = '2026-09'
    ),
    MovingAvg AS (
        SELECT subscriber_id, month, AVG(data_used_gb) OVER (PARTITION BY subscriber_id ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS usage_3m_avg_gb FROM monthly_usage
    ),
    Oct3m AS (
        SELECT subscriber_id, usage_3m_avg_gb FROM MovingAvg WHERE month = '2026-10'
    ),
    UsageTrends AS (
        SELECT 
            s.subscriber_id,
            ROUND(((COALESCE(o.usage_oct_gb, 0) - COALESCE(sp.usage_sep_gb, 0)) * 100.0 / NULLIF(sp.usage_sep_gb, 0)), 2) AS usage_change_pct,
            ROUND(m.usage_3m_avg_gb, 2) AS usage_3m_avg_gb
        FROM subscribers s
        LEFT JOIN OctUsage o ON s.subscriber_id = o.subscriber_id
        LEFT JOIN SepUsage sp ON s.subscriber_id = sp.subscriber_id
        LEFT JOIN Oct3m m ON s.subscriber_id = m.subscriber_id
    )
    SELECT 
        s.subscriber_id,
        p.plan_name AS line,
        {contract_expr},
        {tenure_expr},
        {monthly_expr},
        {calls_expr},
        {autopay_expr},
        COALESCE(t.tickets_90d, 0) AS tickets_90d,
        COALESCE(t.avg_resolution_hours, 0) AS avg_resolution_hours,
        COALESCE(hp.high_priority_tickets, 0) AS high_priority_tickets,
        COALESCE(ut.usage_change_pct, 0) AS usage_change_pct,
        COALESCE(ut.usage_3m_avg_gb, 0) AS usage_3m_avg_gb,
        {reason_expr},
        {offer_expr},
        {churned_expr}
    FROM subscribers s
    LEFT JOIN plans p ON s.plan_id = p.plan_id
    LEFT JOIN TicketStats t ON s.subscriber_id = t.subscriber_id
    LEFT JOIN HighPrioStats hp ON s.subscriber_id = hp.subscriber_id
    LEFT JOIN UsageTrends ut ON s.subscriber_id = ut.subscriber_id
    ORDER BY s.subscriber_id ASC;
    """

    # Time SQL execution
    t0 = time.time()
    df_sql = pd.read_sql_query(q09_sql, conn)
    sql_time = time.time() - t0

    # Independently reproduce q09 with Pandas, using the same source tables.
    t1 = time.time()
    subs = pd.read_sql_query("SELECT * FROM subscribers", conn)
    plans = pd.read_sql_query("SELECT * FROM plans", conn)
    tickets = pd.read_sql_query("SELECT * FROM tickets", conn)
    usage = pd.read_sql_query("SELECT * FROM monthly_usage", conn)

    tickets["resolution_hours"] = pd.to_numeric(tickets["resolution_hours"], errors="coerce")
    ticket_stats = tickets.groupby("subscriber_id").agg(
        tickets_90d=("ticket_id", "count"),
        avg_resolution_hours=("resolution_hours", "mean"),
    ).reset_index()
    ticket_stats["avg_resolution_hours"] = sqlite_round(ticket_stats["avg_resolution_hours"])

    high_priority = (tickets[tickets["urgency"] == "urgent"]
                     .groupby("subscriber_id").size()
                     .rename("high_priority_tickets").reset_index())

    oct_usage = usage[usage["month"] == "2026-10"][["subscriber_id", "data_used_gb"]].rename(
        columns={"data_used_gb": "usage_oct_gb"})
    sep_usage = usage[usage["month"] == "2026-09"][["subscriber_id", "data_used_gb"]].rename(
        columns={"data_used_gb": "usage_sep_gb"})
    usage_sorted = usage.sort_values(["subscriber_id", "month"]).copy()
    usage_sorted["usage_3m_avg_gb"] = usage_sorted.groupby("subscriber_id")["data_used_gb"].transform(
        lambda values: values.rolling(window=3, min_periods=1).mean())
    oct_avg = usage_sorted[usage_sorted["month"] == "2026-10"][["subscriber_id", "usage_3m_avg_gb"]]

    usage_trends = (subs[["subscriber_id"]]
                    .merge(oct_usage, on="subscriber_id", how="left")
                    .merge(sep_usage, on="subscriber_id", how="left")
                    .merge(oct_avg, on="subscriber_id", how="left"))
    denominator = usage_trends["usage_sep_gb"].replace(0, np.nan)
    usage_trends["usage_change_pct"] = (
        (usage_trends["usage_oct_gb"] - usage_trends["usage_sep_gb"]) * 100.0 / denominator
    )
    usage_trends["usage_change_pct"] = sqlite_round(usage_trends["usage_change_pct"]).fillna(0)
    usage_trends["usage_3m_avg_gb"] = sqlite_round(usage_trends["usage_3m_avg_gb"]).fillna(0)

    df_pd = (subs.merge(plans[["plan_id", "plan_name"]], on="plan_id", how="left")
             .merge(ticket_stats, on="subscriber_id", how="left")
             .merge(high_priority, on="subscriber_id", how="left")
             .merge(usage_trends[["subscriber_id", "usage_change_pct", "usage_3m_avg_gb"]],
                    on="subscriber_id", how="left"))
    df_pd["tickets_90d"] = df_pd["tickets_90d"].fillna(0).astype(int)
    df_pd["avg_resolution_hours"] = df_pd["avg_resolution_hours"].fillna(0)
    df_pd["high_priority_tickets"] = df_pd["high_priority_tickets"].fillna(0).astype(int)
    df_pd["usage_change_pct"] = df_pd["usage_change_pct"].fillna(0)
    df_pd["usage_3m_avg_gb"] = df_pd["usage_3m_avg_gb"].fillna(0)
    df_pd = df_pd.rename(columns={"plan_name": "line"})
    df_pd = df_pd[[
        "subscriber_id", "line", "contract", "tenure_months", "monthly_charges_inr",
        "support_calls_30d", "autopay", "tickets_90d", "avg_resolution_hours",
        "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb",
        "cancellation_reason", "retention_offer_declined", "churned"
    ]].sort_values("subscriber_id").reset_index(drop=True)
    pandas_time = time.time() - t1

    # Compare independent SQL and Pandas outputs after stable key ordering.
    df_sql = df_sql.sort_values("subscriber_id").reset_index(drop=True)
    comparison_columns = [column for column in df_sql.columns if column in df_pd.columns]
    if comparison_columns != list(df_sql.columns) or list(df_pd.columns) != list(df_sql.columns):
        raise ValueError("SQL and Pandas feature columns do not match.")
    numeric_columns = df_sql.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = [column for column in df_sql.columns if column not in numeric_columns]
    differences = []
    for column in numeric_columns:
        left = pd.to_numeric(df_sql[column], errors="coerce")
        right = pd.to_numeric(df_pd[column], errors="coerce")
        diff = (left - right).abs()
        differences.extend(diff.dropna().tolist())
        if not left.isna().equals(right.isna()):
            raise AssertionError(f"SQL/Pandas null mismatch in column {column}")
    categorical_match = all(
        df_sql[column].fillna("").astype(str).equals(df_pd[column].fillna("").astype(str))
        for column in categorical_columns
    )
    max_diff = float(max(differences)) if differences else 0.0
    parity_passed = categorical_match and max_diff <= 1e-6

    # Save outputs
    df_sql.to_csv("outputs/subscriber_features.csv", index=False)
    
    reconciliation_report = {
        "status": "passed" if parity_passed else "failed",
        "sql_rows": len(df_sql),
        "pandas_rows": len(df_pd),
        "columns_compared": len(comparison_columns),
        "max_numeric_abs_diff": max_diff,
        "categorical_columns_match": categorical_match,
        "tolerance": 1e-6,
    }
    with open("outputs/reconciliation.json", "w") as f:
        json.dump(reconciliation_report, f, indent=2)

    engine_comp = [
        {"operation": "SQLite feature query", "execution_time_seconds": round(sql_time, 4)},
        {"operation": "Pandas feature calculation and parity check", "execution_time_seconds": round(pandas_time, 4)}
    ]
    pd.DataFrame(engine_comp).to_csv("outputs/engine_comparison.csv", index=False)
    
    conn.close()
    if not parity_passed:
        raise AssertionError(f"SQL/Pandas feature parity failed: {reconciliation_report}")
    print(f"Reconciliation and engine benchmarks complete: {reconciliation_report}")

if __name__ == "__main__":
    reconcile()
    
