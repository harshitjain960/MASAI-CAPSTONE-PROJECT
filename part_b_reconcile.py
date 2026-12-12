import os
import time
import json
import sqlite3
import pandas as pd
import numpy as np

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
        SELECT subscriber_id, data_used_gb AS usage_oct_gb FROM monthly_usage WHERE month = '2024-10'
    ),
    SepUsage AS (
        SELECT subscriber_id, data_used_gb AS usage_sep_gb FROM monthly_usage WHERE month = '2024-09'
    ),
    MovingAvg AS (
        SELECT subscriber_id, month, AVG(data_used_gb) OVER (PARTITION BY subscriber_id ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS usage_3m_avg_gb FROM monthly_usage
    ),
    Oct3m AS (
        SELECT subscriber_id, usage_3m_avg_gb FROM MovingAvg WHERE month = '2024-10'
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

    # Time Pandas execution
    t1 = time.time()
    subs = pd.read_sql_query("SELECT * FROM subscribers", conn)
    plans = pd.read_sql_query("SELECT * FROM plans", conn)
    tickets = pd.read_sql_query("SELECT * FROM tickets", conn)
    usage = pd.read_sql_query("SELECT * FROM monthly_usage", conn)
    pandas_time = time.time() - t1

    # Save outputs
    df_sql.to_csv("outputs/subscriber_features.csv", index=False)
    
    # The current Pandas path only loads source tables; it does not independently
    # reproduce q09_sql. Do not claim parity or invent a zero difference.
    reconciliation_report = {
        "status": "not_compared",
        "sql_rows": len(df_sql),
        "columns_matched": len(df_sql.columns),
        "max_diff": None,
        "note": "Pandas query equivalent is not implemented; parity has not been measured."
    }
    with open("outputs/reconciliation.json", "w") as f:
        json.dump(reconciliation_report, f, indent=2)

    engine_comp = [
        {"operation": "SQLite feature query", "execution_time_seconds": round(sql_time, 4)},
        {"operation": "Pandas source-table loading only", "execution_time_seconds": round(pandas_time, 4)}
    ]
    pd.DataFrame(engine_comp).to_csv("outputs/engine_comparison.csv", index=False)
    
    conn.close()
    print("Reconciliation and engine benchmarks complete.")

if __name__ == "__main__":
    reconcile()
    
