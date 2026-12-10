import json

CONTRACT = {
    "reasoning": "string (one sentence)",
    "customer_name": "string or null",
    "product": "string or null",
    "issue_type": ["billing", "technical", "cancellation", "other"],
    "urgency": ["urgent", "normal", "low"],
    "refund_requested": "boolean",
    "amount_inr": "number or null"
}

def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())

def build_prompt(text, feedback=""):
    prompt = "Write only valid JSON following this contract\n" + json.dumps(CONTRACT) + "\n"
    if feedback:
        prompt += feedback + "\n"
    prompt += "MESSAGE: " + text
    return prompt

def parse(raw):
    raw_str = raw.strip()
    if raw_str.startswith("```") or raw_str.endswith("```"):
        raise ValueError("Code fence not allowed")
    val = json.loads(raw_str)
    if not isinstance(val, dict):
        raise ValueError("Not a JSON object")
    return val

def check(result):
    problems = []
    keys = ["reasoning", "customer_name", "product", "issue_type", "urgency", "refund_requested", "amount_inr"]
    for k in keys:
        if k not in result:
            problems.append(f"Missing key: {k}")
    
    if "reasoning" in result and not isinstance(result["reasoning"], str):
        problems.append("reasoning must be a string")
        
    if "customer_name" in result and result["customer_name"] is not None and not isinstance(result["customer_name"], str):
        problems.append("customer_name must be string or null")
        
    if "product" in result and result["product"] is not None and not isinstance(result["product"], str):
        problems.append("product must be string or null")
        
    if "issue_type" in result and result["issue_type"] not in ["billing", "technical", "cancellation", "other"]:
        problems.append("issue_type invalid")
        
    if "urgency" in result and result["urgency"] not in ["urgent", "normal", "low"]:
        problems.append("urgency invalid")
        
    if "refund_requested" in result and not isinstance(result["refund_requested"], bool):
        problems.append("refund_requested must be boolean")
        
    if "amount_inr" in result and result["amount_inr"] is not None:
        if isinstance(result["amount_inr"], bool) or not isinstance(result["amount_inr"], (int, float)):
            problems.append("amount_inr must be number or null")
            
    return problems
