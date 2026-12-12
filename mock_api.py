import os

import pandas as pd


class MockTicketAPI:
    def __init__(self):
        self.authenticated = False

    def authenticate(self, token="valid_token"):
        self.authenticated = token == "valid_token"
        return self.authenticated

    def get_tickets(self):
        if not self.authenticated:
            raise PermissionError("Authentication failure: 401 Unauthorized")

        for path in ("data/tickets_raw.csv", "data/tickets.csv", "data/raw/tickets.csv",
                     "data/clean/tickets.csv"):
            if os.path.isfile(path) and os.path.getsize(path) > 0:
                return pd.read_csv(path).to_dict(orient="records")

        raise FileNotFoundError(
            "Ticket data was not found. Add a ticket CSV under data/ before running ingestion. "
            "Synthetic records are not generated automatically."
        )

    def fetch_tickets(self):
        return self.get_tickets()
