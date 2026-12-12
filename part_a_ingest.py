import os
import json
import pandas as pd
from mock_api import MockTicketAPI

def run_ingestion():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/raw", exist_ok=True)
    
    # 1. Ingest plans
    if os.path.exists("data/plans.csv") and os.path.getsize("data/plans.csv") > 0:
        plans_df = pd.read_csv("data/plans.csv")
        plans_df.to_csv("data/raw/plans.csv", index=False)
    
    # 2. Ingest agents
    if os.path.exists("data/agents.csv") and os.path.getsize("data/agents.csv") > 0:
        agents_df = pd.read_csv("data/agents.csv")
        agents_df.to_csv("data/raw/agents.csv", index=False)
        
    # 3. Ingest subscribers
    if os.path.exists("data/subscribers_raw.csv") and os.path.getsize("data/subscribers_raw.csv") > 0:
        subs_df = pd.read_csv("data/subscribers_raw.csv")
    elif os.path.exists("data/raw_subscribers.csv") and os.path.getsize("data/raw_subscribers.csv") > 0:
        subs_df = pd.read_csv("data/raw_subscribers.csv")
        subs_df.to_csv("data/raw/subscribers.csv", index=False)
    elif os.path.exists("data/subscribers.csv") and os.path.getsize("data/subscribers.csv") > 0:
        subs_df = pd.read_csv("data/subscribers.csv")
        subs_df.to_csv("data/raw/subscribers.csv", index=False)

    # 4. Fetch tickets via MockTicketAPI with authentication handling
    api = MockTicketAPI()
    auth_failure_retried = False
    try:
        tickets_list = api.fetch_tickets()
    except Exception as e:
        if isinstance(e, PermissionError) or "Authentication" in str(e) or "401" in str(e):
            auth_failure_retried = True
            api.authenticate()
            tickets_list = api.fetch_tickets()
        else:
            raise e
            
    tickets_df = pd.DataFrame(tickets_list)
    if "priority" in tickets_df.columns and "urgency" not in tickets_df.columns:
        priority_map = {"High": "urgent", "Medium": "normal", "Low": "low"}
        tickets_df["urgency"] = tickets_df["priority"].map(priority_map).fillna("normal")
    tickets_df.to_csv("data/raw/tickets.csv", index=False)
    
    # 5. Ingest monthly usage
    if os.path.exists("data/monthly_usage_raw.csv") and os.path.getsize("data/monthly_usage_raw.csv") > 0:
        usage_df = pd.read_csv("data/monthly_usage_raw.csv")
        usage_df.to_csv("data/raw/monthly_usage.csv", index=False)
    elif os.path.exists("data/monthly_usage.csv") and os.path.getsize("data/monthly_usage.csv") > 0:
        usage_df = pd.read_csv("data/monthly_usage.csv")
        usage_df.to_csv("data/raw/monthly_usage.csv", index=False)
        
    ingest_report = {
        "status": "success",
        "auth_failure_retried": auth_failure_retried,
        "raw_tickets_count": len(tickets_df)
    }
    with open("outputs/ingest_report.json", "w") as f:
        json.dump(ingest_report, f, indent=2)
        
    print("Ingest complete. Saved outputs/ingest_report.json")

def _read_safe(path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return pd.read_csv(path)
    return pd.DataFrame()

def fetch_all():
    run_ingestion()
    return {
        "plans": _read_safe("data/raw/plans.csv"),
        "agents": _read_safe("data/raw/agents.csv"),
        "subscribers": _read_safe("data/raw/subscribers.csv"),
        "tickets": _read_safe("data/raw/tickets.csv"),
        "monthly_usage": _read_safe("data/raw/monthly_usage.csv")
    }

if __name__ == "__main__":
    run_ingestion()
    
