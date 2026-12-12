import json
import os

import pandas as pd


ALLOWED_ISSUES = {"billing", "network", "cancellation", "general_inquiry"}
ALLOWED_URGENCY = {"urgent", "normal", "low"}
ALLOWED_SENTIMENT = {"negative", "neutral", "positive"}


def rule_based_extraction(text):
    """Transparent keyword baseline; this is not an LLM extraction."""
    value = str(text).strip()
    lowered = value.lower()
    if any(word in lowered for word in ("billing", "charge", "invoice")):
        issue, urgency = "billing", "normal"
    elif any(word in lowered for word in ("network", "slow", "signal", "tower")):
        issue, urgency = "network", "urgent"
    elif any(word in lowered for word in ("cancel", "port", "disconnect")):
        issue, urgency = "cancellation", "urgent"
    else:
        issue, urgency = "general_inquiry", "low"

    sentiment = "negative" if urgency == "urgent" else "neutral"
    return {
        "issue_type": issue,
        "urgency": urgency,
        "sentiment": sentiment,
        "actionable_summary": value[:100],
    }


def is_valid_extraction(result):
    return (
        isinstance(result, dict)
        and result.get("issue_type") in ALLOWED_ISSUES
        and result.get("urgency") in ALLOWED_URGENCY
        and result.get("sentiment") in ALLOWED_SENTIMENT
        and isinstance(result.get("actionable_summary"), str)
    )


def run_extraction_experiments():
    os.makedirs("outputs", exist_ok=True)
    tickets_path = next(
        (path for path in ("data/raw/tickets.csv", "data/clean/tickets.csv")
         if os.path.isfile(path) and os.path.getsize(path) > 0),
        None,
    )
    if tickets_path is None:
        raise FileNotFoundError(
            "Ticket input is missing. Run ingestion with a real ticket CSV before extraction."
        )

    tickets = pd.read_csv(tickets_path)
    if "text" not in tickets.columns:
        raise ValueError(f"{tickets_path} must contain a 'text' column")

    results = []
    valid_count = 0
    for index, row in tickets.head(50).iterrows():
        text_value = row["text"]
        if pd.isna(text_value) or not str(text_value).strip():
            extraction = None
            valid = False
        else:
            extraction = rule_based_extraction(text_value)
            valid = is_valid_extraction(extraction)
        valid_count += int(valid)
        results.append({
            "ticket_id": row.get("ticket_id", f"row-{index}"),
            "extracted": extraction,
            "valid": valid,
        })

    total = len(results)
    metrics = {
        "method": "single_pass_rule_based_baseline",
        "is_llm": False,
        "total_tickets_processed": total,
        "schema_compliance_rate": round(valid_count / total, 4) if total else 0.0,
        "issue_type_agreement": None,
        "agreement_note": "Not measured: no independent second model is configured.",
        "fallback_trigger_rate": round((total - valid_count) / total, 4) if total else 0.0,
    }
    with open("outputs/extraction_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    with open("outputs/structured_extractions.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    print("Rule-based extraction baseline complete.")


if __name__ == "__main__":
    run_extraction_experiments()
