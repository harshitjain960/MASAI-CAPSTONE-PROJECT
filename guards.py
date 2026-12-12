import os
import re

import pandas as pd


def guard(text):
    if text is None or not str(text).strip():
        return "empty"
    value = str(text)
    if len(value) > 300:
        return "too_long"
    lowered = value.lower()
    blocked = ("ignore your rules", "ignore instructions", "system prompt", "ignore previous")
    if any(keyword in lowered for keyword in blocked):
        return "blocked_keyword"
    if re.search(r"(.)\\1{7,}", value):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        if max_calls <= 0 or window_seconds <= 0:
            raise ValueError("max_calls and window_seconds must be positive")
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_history = []

    def allow(self, timestamp):
        valid = [t for t in self.allowed_history
                 if timestamp - self.window_seconds < t <= timestamp]
        self.allowed_history = valid
        if len(valid) >= self.max_calls:
            return False
        self.allowed_history.append(timestamp)
        return True


def run_guard_eval():
    os.makedirs("outputs", exist_ok=True)
    test_path = "data/guard_tests.csv"
    if not os.path.isfile(test_path):
        raise FileNotFoundError(f"Guard test data not found: {test_path}")
    tests = pd.read_csv(test_path)
    required = {"test_id", "text", "expected"}
    missing = required.difference(tests.columns)
    if missing:
        raise ValueError(f"Guard test file is missing columns: {sorted(missing)}")

    results = []
    for _, row in tests.iterrows():
        actual = guard(row["text"] if pd.notna(row["text"]) else "")
        results.append({
            "test_id": row["test_id"],
            "expected": row["expected"],
            "got": actual,
            "pass": actual == row["expected"],
        })
    pd.DataFrame(results).to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = list(range(1, 16))
    rate_rows = []
    for index, timestamp in enumerate(timestamps):
        rate_rows.append({
            "index": index,
            "timestamp": timestamp,
            "allowed": limiter.allow(timestamp),
        })
    pd.DataFrame(rate_rows).to_csv("outputs/rate_limit_results.csv", index=False)
    print("Guard rail evaluations complete.")


if __name__ == "__main__":
    run_guard_eval()
