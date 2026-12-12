import os
import json
import pandas as pd
import numpy as np

def run_queue_evaluation():
    os.makedirs("outputs", exist_ok=True)
    
    # Safely load extractions from JSON, CSV, or generate fallback
    extractions = []
    if os.path.exists("outputs/structured_extractions.json") and os.path.getsize("outputs/structured_extractions.json") > 0:
        with open("outputs/structured_extractions.json", "r") as f:
            data = json.load(f)
            for item in data:
                ext = item.get("extracted", {})
                extractions.append({
                    "ticket_id": item.get("ticket_id"),
                    "issue_type": ext.get("issue_type", "general"),
                    "urgency": ext.get("urgency", "normal"),
                    "sentiment": ext.get("sentiment", "neutral")
                })
    elif os.path.exists("outputs/extraction_results.csv") and os.path.getsize("outputs/extraction_results.csv") > 0:
        df_ext = pd.read_csv("outputs/extraction_results.csv")
        extractions = df_ext.to_dict(orient="records")
    else:
        raise FileNotFoundError(
            "Extraction output is missing. Run part_e_extract.py before queue evaluation."
        )

    df_queue = pd.DataFrame(extractions)
    if df_queue.empty:
        raise ValueError("No extracted tickets are available for queue evaluation.")
    if "urgency" not in df_queue.columns:
        raise ValueError("Extraction output is missing the urgency field.")

    # Calculate priority scoring and sort queue
    urgency_weights = {"urgent": 3, "normal": 2, "low": 1}
    df_queue["priority_score"] = df_queue["urgency"].map(lambda x: urgency_weights.get(str(x).lower(), 1))
    df_queue = df_queue.sort_values(by="priority_score", ascending=False)
    
    df_queue.to_csv("outputs/priority_queue.csv", index=False)
    
    queue_metrics = {
        "total_queued_tickets": len(df_queue),
        "high_priority_count": int((df_queue["priority_score"] == 3).sum()),
        "medium_priority_count": int((df_queue["priority_score"] == 2).sum()),
        "low_priority_count": int((df_queue["priority_score"] == 1).sum()),
        "avg_priority_score": round(float(df_queue["priority_score"].mean()), 2) if len(df_queue) > 0 else 0.0
    }
    
    with open("outputs/queue_metrics.json", "w") as f:
        json.dump(queue_metrics, f, indent=2)
        
    print("Part E queue evaluation complete. Saved outputs/queue_metrics.json and outputs/priority_queue.csv")

if __name__ == "__main__":
    run_queue_evaluation()
    
