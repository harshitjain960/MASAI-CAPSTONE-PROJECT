DROP TABLE IF EXISTS monthly_usage;
DROP TABLE IF EXISTS tickets;
DROP TABLE IF EXISTS subscribers;
DROP TABLE IF EXISTS agents;
DROP TABLE IF EXISTS plans;

CREATE TABLE plans (
    plan_id TEXT PRIMARY KEY,
    plan_name TEXT,
    line TEXT,
    monthly_fee_inr REAL,
    data_limit_gb REAL,
    voice_minutes_limit INTEGER,
    sms_limit INTEGER
);

CREATE TABLE agents (
    agent_id TEXT PRIMARY KEY,
    agent_name TEXT,
    department TEXT,
    location TEXT
);

CREATE TABLE subscribers (
    subscriber_id TEXT PRIMARY KEY,
    name TEXT,
    email TEXT,
    city TEXT,
    plan_id TEXT,
    signup_date TEXT,
    status TEXT,
    contract TEXT,
    tenure_months INTEGER,
    monthly_charges_inr REAL,
    support_calls_30d INTEGER,
    autopay TEXT,
    cancellation_reason TEXT,
    retention_offer_declined INTEGER,
    churned INTEGER,
    FOREIGN KEY (plan_id) REFERENCES plans(plan_id)
);

CREATE TABLE tickets (
    ticket_id TEXT PRIMARY KEY,
    subscriber_id TEXT,
    agent_id TEXT,
    category TEXT,
    urgency TEXT,
    status TEXT,
    resolution_hours REAL,
    created_at TEXT,
    text TEXT,
    channel TEXT,
    city TEXT,
    FOREIGN KEY (subscriber_id) REFERENCES subscribers(subscriber_id),
    FOREIGN KEY (agent_id) REFERENCES agents(agent_id)
);

CREATE TABLE monthly_usage (
    usage_id INTEGER PRIMARY KEY AUTOINCREMENT,
    subscriber_id TEXT,
    month TEXT,
    data_used_gb REAL,
    voice_minutes INTEGER,
    sms_count INTEGER,
    overage_charges_inr REAL,
    FOREIGN KEY (subscriber_id) REFERENCES subscribers(subscriber_id)
);
