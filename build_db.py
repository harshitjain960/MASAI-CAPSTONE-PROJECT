"""Build the SQLite database from the generated/clean project CSV files."""
import os
import sqlite3

import pandas as pd


def _load_csv(names):
    for name in names:
        for folder in ("data/clean", "data/raw", "data"):
            path = os.path.join(folder, name)
            if os.path.isfile(path) and os.path.getsize(path) > 0:
                return pd.read_csv(path)
    return pd.DataFrame()


def _rename_available(frame, aliases):
    """Rename a source alias only when the target column is not already present."""
    frame = frame.copy()
    for target, candidates in aliases.items():
        if target not in frame.columns:
            for candidate in candidates:
                if candidate in frame.columns:
                    frame = frame.rename(columns={candidate: target})
                    break
    return frame


def _write(frame, table, conn, required=()):
    if frame.empty:
        return frame
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{table} input is missing required columns: {missing}")
    frame.to_sql(table, conn, if_exists="append", index=False)
    return frame


def build_database():
    os.makedirs("data", exist_ok=True)
    db_path = "data/care.db"
    if os.path.exists(db_path):
        os.remove(db_path)

    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        with open("schema.sql", "r", encoding="utf-8") as handle:
            conn.executescript(handle.read())

        plans = _rename_available(_load_csv(["plans.csv"]), {
            "monthly_fee_inr": ["monthly_price_inr"],
            "data_limit_gb": ["data_cap_gb"],
        })
        plans = plans[[c for c in (
            "plan_id", "plan_name", "line", "monthly_fee_inr", "data_limit_gb",
            "voice_minutes_limit", "sms_limit"
        ) if c in plans.columns]].drop_duplicates("plan_id")
        _write(plans, "plans", conn, ("plan_id",))
        valid_plans = set(plans["plan_id"].dropna())

        agents = _rename_available(_load_csv(["agents.csv"]), {
            "location": ["city"],
        })
        agents = agents[[c for c in (
            "agent_id", "agent_name", "department", "location"
        ) if c in agents.columns]].drop_duplicates("agent_id")
        _write(agents, "agents", conn, ("agent_id",))
        valid_agents = set(agents["agent_id"].dropna())

        subscribers = _load_csv(["subscribers.csv", "subscribers_raw.csv", "raw_subscribers.csv"])
        if not subscribers.empty:
            if "status" not in subscribers.columns and "churned" in subscribers.columns:
                churned = pd.to_numeric(subscribers["churned"], errors="coerce").fillna(0)
                subscribers["status"] = churned.map(lambda value: "cancelled" if value else "active")
            cols = ["subscriber_id", "name", "email", "city", "plan_id", "signup_date", "status",
                    "contract", "tenure_months", "monthly_charges_inr", "support_calls_30d",
                    "autopay", "cancellation_reason", "retention_offer_declined", "churned"]
            subscribers = subscribers[[c for c in cols if c in subscribers.columns]]
            subscribers = subscribers.drop_duplicates("subscriber_id", keep="last")
            if valid_plans and "plan_id" in subscribers.columns:
                subscribers = subscribers[subscribers["plan_id"].isin(valid_plans)]
            _write(subscribers, "subscribers", conn, ("subscriber_id",))
        valid_subs = set(subscribers["subscriber_id"].dropna()) if not subscribers.empty else set()

        tickets = _load_csv(["tickets.csv", "tickets_raw.csv"])
        if not tickets.empty:
            if "urgency" not in tickets.columns and "priority" in tickets.columns:
                tickets["urgency"] = tickets["priority"].map(
                    {"High": "urgent", "Medium": "normal", "Low": "low"}
                ).fillna("normal")
            cols = ["ticket_id", "subscriber_id", "agent_id", "category", "urgency",
                    "status", "resolution_hours", "created_at", "text", "channel", "city"]
            tickets = tickets[[c for c in cols if c in tickets.columns]]
            tickets = tickets.drop_duplicates("ticket_id", keep="last")
            if valid_subs and "subscriber_id" in tickets.columns:
                tickets = tickets[tickets["subscriber_id"].isin(valid_subs)]
            if valid_agents and "agent_id" in tickets.columns:
                tickets = tickets[tickets["agent_id"].isin(valid_agents)]
            _write(tickets, "tickets", conn, ("ticket_id", "subscriber_id"))

        usage = _rename_available(_load_csv(["monthly_usage.csv", "monthly_usage_raw.csv"]), {
            "data_used_gb": ["data_gb"],
        })
        cols = ["subscriber_id", "month", "data_used_gb", "voice_minutes",
                "sms_count", "overage_charges_inr"]
        usage = usage[[c for c in cols if c in usage.columns]].drop_duplicates()
        if valid_subs and "subscriber_id" in usage.columns:
            usage = usage[usage["subscriber_id"].isin(valid_subs)]
        if not usage.empty:
            _write(usage, "monthly_usage", conn, ("subscriber_id", "month", "data_used_gb"))

        counts = {
            table: int(pd.read_sql_query(f"SELECT COUNT(*) AS n FROM {table}", conn)["n"].iloc[0])
            for table in ("plans", "agents", "subscribers", "tickets", "monthly_usage")
        }

    print(f"Database built at {db_path}: {counts}")


if __name__ == "__main__":
    build_database()
