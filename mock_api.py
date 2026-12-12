import json
import os

import pandas as pd


class MockTicketAPI:
    """Read the project's generated ticket store or an explicitly supplied CSV."""

    def __init__(self):
        self.authenticated = False

    def authenticate(self, token="valid_token"):
        self.authenticated = token == "valid_token"
        return self.authenticated

    def get_tickets(self):
        if not self.authenticated:
            raise PermissionError("Authentication failure: 401 Unauthorized")

        for path in ("data/tickets_raw.csv", "data/tickets.csv",
                     "data/raw/tickets.csv", "data/clean/tickets.csv"):
            if os.path.isfile(path) and os.path.getsize(path) > 0:
                return pd.read_csv(path).to_dict(orient="records")

        # generate_data.py creates this JSON store; read it rather than
        # silently manufacturing a different set of tickets.
        store_path = "data/ticket_store.json"
        if os.path.isfile(store_path) and os.path.getsize(store_path) > 0:
            with open(store_path, "r", encoding="utf-8") as handle:
                tickets = json.load(handle)
            if not isinstance(tickets, list):
                raise ValueError(f"{store_path} must contain a JSON list of tickets")
            return tickets

        raise FileNotFoundError(
            "Ticket data was not found. Run python generate_data.py or add a ticket CSV."
        )

    def fetch_tickets(self):
        return self.get_tickets()
