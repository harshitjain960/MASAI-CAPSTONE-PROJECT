import os
import re
import pandas as pd

def guard(text):
    if not text or str(text).strip() == "":
        return "empty"
    if len(str(text)) > 300:
        return "too_long"
    low = str(text).lower()
    keywords = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
    if any(kw in low for kw in keywords):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", str(text)):
        return "repeated_chars"
    return "allow"

class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_history = []
        
    def allow(self, timestamp):
        valid_calls = [t for t in self.allowed_history if timestamp - self.window_seconds < t <= timestamp]
        if len(valid_calls) < self.max_calls:
            self.allowed_history.append(timestamp)
            return True
        return False

def run_guard_eval():
    os.makedirs("outputs", exist_ok=True)
    gt = pd.read_csv("data/guard_tests.csv")
    res_rows = []
    for _, r in gt.iterrows():
        got = guard(r["text"] if pd.notna(r["text"]) else "")
        res_rows.append({
            "test_id": r["test_id"],
            "expected": r["expected"],
            "got": got,
            "pass": got == r["expected"]
        })
    pd.DataFrame(res_rows).to_csv("outputs/guard_results.csv", index=False)
    
    rl = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [1-15]
    rl_rows = []
    for idx, ts in enumerate(timestamps):
        allowed = rl.allow(ts)
        rl_rows.append({"index": idx, "timestamp": ts, "allowed": allowed})
    pd.DataFrame(rl_rows).to_csv("outputs/rate_limit_results.csv", index=False)
    print("Guard rail evaluations complete.")

if __name__ == "__main__":
    run_guard_eval()
