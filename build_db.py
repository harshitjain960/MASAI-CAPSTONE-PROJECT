import os
import sqlite3
import pandas as pd

def build_database():
    os.makedirs("data", exist_ok=True)
    db_path = "data/care.db"
    
    if os.path.exists(db_path):
        os.remove(db_path)
        
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    with open("schema.sql", "r") as f:
        schema_sql = f.read()
    cursor.executescript(schema_sql)
    conn.commit()
    
    # Helper to find and load valid CSV
    def load_df(names):
        for name in names:
            for folder in ["data/clean/", "data/raw/", "data/"]:
                path = os.path.join(folder, name)
                if os.path.exists(path) and os.path.getsize(path) > 0:
                    return pd.read_csv(path)
        return pd.DataFrame()

    # 1. Populate Plans
    plans_df = load_df(["plans.csv"])
    if not plans_df.empty:
        cols = [c for c in ["plan_id", "plan_name", "monthly_fee_inr", "data_limit_gb", "voice_minutes_limit", "sms_limit"] if c in plans_df.columns]
        plans_df = plans_df[cols].drop_duplicates(subset=["plan_id"])
        plans_df.to_sql("plans", conn, if_exists="append", index=False)
    valid_plan_ids = set(plans_df["plan_id"].dropna().unique()) if not plans_df.empty and "plan_id" in plans_df.columns else set()

    # 2. Populate Agents
    agents_df = load_df(["agents.csv"])
    if not agents_df.empty:
        cols = [c for c in ["agent_id", "agent_name", "department", "location"] if c in agents_df.columns]
        agents_df = agents_df[cols].drop_duplicates(subset=["agent_id"])
        agents_df.to_sql("agents", conn, if_exists="append", index=False)
    valid_agent_ids = set(agents_df["agent_id"].dropna().unique()) if not agents_df.empty and "agent_id" in agents_df.columns else set()

    # 3. Populate Subscribers
    subs_df = load_df(["subscribers.csv", "subscribers_raw.csv"])
    if not subs_df.empty:
        cols = [c for c in ["subscriber_id", "name", "email", "city", "plan_id", "signup_date", "status"] if c in subs_df.columns]
        subs_df = subs_df[cols].drop_duplicates(subset=["subscriber_id"]).copy()
        if valid_plan_ids and "plan_id" in subs_df.columns:
            subs_df = subs_df[subs_df["plan_id"].isin(valid_plan_ids)]
        subs_df.to_sql("subscribers", conn, if_exists="append", index=False)
    valid_sub_ids = set(subs_df["subscriber_id"].dropna().unique()) if not subs_df.empty and "subscriber_id" in subs_df.columns else set()

    # 4. Populate Tickets
    tickets_df = load_df(["tickets.csv", "tickets_raw.csv"])
    if not tickets_df.empty:
        cols = [c for c in ["ticket_id", "subscriber_id", "agent_id", "category", "urgency", "status", "resolution_hours", "created_at", "text"] if c in tickets_df.columns]
        tickets_df = tickets_df[cols].drop_duplicates(subset=["ticket_id"]).copy()
        if valid_sub_ids and "subscriber_id" in tickets_df.columns:
            tickets_df = tickets_df[tickets_df["subscriber_id"].isin(valid_sub_ids)]
        if valid_agent_ids and "agent_id" in tickets_df.columns:
            tickets_df = tickets_df[tickets_df["agent_id"].isin(valid_agent_ids)]
        tickets_df.to_sql("tickets", conn, if_exists="append", index=False)

    # 5. Populate Monthly Usage
    usage_df = load_df(["monthly_usage.csv", "monthly_usage_raw.csv"])
    if not usage_df.empty:
        cols = [c for c in ["subscriber_id", "month", "data_used_gb", "voice_minutes", "sms_count", "overage_charges_inr"] if c in usage_df.columns]
        usage_df = usage_df[cols].drop_duplicates().copy()
        if valid_sub_ids and "subscriber_id" in usage_df.columns:
            usage_df = usage_df[usage_df["subscriber_id"].isin(valid_sub_ids)]
        usage_df.to_sql("monthly_usage", conn, if_exists="append", index=False)

    conn.commit()
    conn.close()
    print("Database built successfully at data/care.db")

if __name__ == "__main__":
    build_database()
    
