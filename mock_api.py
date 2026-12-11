import os
import pandas as pd

class MockTicketAPI:
    def __init__(self):
        self.authenticated = False

    def authenticate(self, token="valid_token"):
        if token == "valid_token":
            self.authenticated = True
            return True
        return False

    def get_tickets(self):
        if not self.authenticated:
            raise Exception("Authentication failure: 401 Unauthorized")
            
        # Check standard data paths
        for path in ["data/tickets_raw.csv", "data/tickets.csv", "data/clean/tickets.csv"]:
            if os.path.exists(path) and os.path.getsize(path) > 0:
                return pd.read_csv(path).to_dict(orient="records")
                
        # Fallback synthetic ticket generation if file is missing
        fallback_tickets = []
        for i in range(1, 301):
            tid = f"T{i:04d}"
            sid = f"S{(i % 200) + 1:04d}"
            cat = ["billing", "technical", "cancellation", "other"][i % 4]
            urg = ["urgent", "normal", "low"][i % 3]
            fallback_tickets.append({
                "ticket_id": tid,
                "subscriber_id": sid,
                "category": cat,
                "urgency": urg,
                "text": f"Customer ticket {tid} regarding {cat} issue.",
                "created_at": "2026-01-01 10:00:00"
            })
        return fallback_tickets

    def fetch_tickets(self):
        return self.get_tickets()
        
