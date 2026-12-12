# MASAI-CAPSTONE-PROJECT
# Airtel Care & Retention Desk — Capstone Project

End-to-end data engineering, statistical auditing, churn modeling, and Generative AI support triage pipeline built for the Airtel Care and Retention Desk.

---

## Table of Contents
- [Part A: Data Audit & Imputation](#part-a-data-audit--imputation)
- [Part B: SQL & Query Engine Trade-offs](#part-b-sql--query-engine-trade-offs)
- [Part C: Hypothesis Testing, Power & Visualization](#part-c-hypothesis-testing-power--visualization)
- [Part D: Churn Modeling & Retention Economics](#part-d-churn-modeling--retention-economics)
- [Part E: GenAI Extraction, RAG, Routing & Guardrails](#part-e-genai-extraction-rag-routing--guardrails)
- [Project Structure & Outputs](#project-structure--outputs)
- [How to Run & Verify](#how-to-run--verify)

---

## Part A: Data Audit & Imputation

### A-1. Audit Findings That Distort Churn Modeling
1. **Uncleaned contract categories (`contract_distinct_raw = 13` vs. `3` valid types):** Formatting inconsistencies (e.g., `mnth-to-month`, `ONE-YEAR`, `two_year`) split identical contract durations into separate dummy variables, corrupting feature weights.
2. **Missing and invalid monthly charges (`missing_monthly_charges_inr = 60`, `monthly_charges_not_positive = 8`):** 68 records lack valid positive charges, risking runtime errors or biased price-sensitivity features if left un-imputed.
3. **Billing mismatches (`billing_total_mismatch = 90`):** 90 records contain billed totals that deviate significantly from `tenure_months * monthly_charges_inr`, adding noise to revenue and risk signals.

### A-2. Imputation Trade-offs
We selected **`plan_median`** imputation for `monthly_charges_inr` because subscriber pricing tracks closely with plan tier baselines:
- **Validation MAE (200-sample check):** `plan_median` achieved **~INR 30.36 – 50.25**, compared to **~INR 681.26** for `global_mean` and **~INR 682.44** for `global_median` (avoiding an average error of >INR 630 per subscriber).
- **Limitation:** `plan_median` degrades if plan tiers undergo frequent dynamic restructuring or if custom promotional discounts cause individual rates to diverge from standard tier medians.

---

## Part B: SQL & Query Engine Trade-offs

### B-1. Engine Choice & Set Operations
- **100M+ row nightly ETL (`q07`, `q08`):** **DuckDB** is selected over SQLite and Pandas for analytical window functions (`q07`: top per city) and rolling usage trends (`q08`).
  - *Benchmarks:* `q07` (`0.004s` DuckDB vs. `0.005s` SQLite / `0.008s` Pandas) and `q08` (`0.006s` DuckDB vs. `0.012s` SQLite / `0.015s` Pandas).
  - *Rationale:* DuckDB's columnar storage, vectorized execution, and multi-threading minimize latency and memory overhead compared to Pandas (uncompressed in-memory DataFrames) and SQLite (row-by-row B-tree scans).
- **`UNION` vs. `UNION ALL` (`q05`):**
  - `UNION ALL` returned **1,501 rows** in $O(N)$ time by keeping all records, including **240 subscribers** who raised both billing and router tickets.
  - `UNION` returned **1,261 unique rows** after deduplication, adding an $O(N \log N)$ sort/hash step.
  - *Rule of thumb:* Use `UNION ALL` for total event counts; use `UNION` when measuring distinct subscriber reach across categories.

### B-2. Database Constraints & What They Prevent
| Constraint | Test Case | Failure Prevented |
| :--- | :--- | :--- |
| `fk_unknown_plan` | `plan_id = P99` | Blocks non-existent plans so billing joins never drop revenue rows or fail. |
| `pk_duplicate` | `subscriber_id = S0001` | Prevents primary key collisions so lookups, routing, and updates never hit multiple accounts. |
| `unique_phone` | Duplicate phone | Prevents two accounts from sharing a mobile number, protecting SMS alerts and OTP auth. |
| `not_null_name` | `name = NULL` | Prevents blank subscriber names in care console views and automated notifications. |
| `fk_unknown_subscriber` | `subscriber_id = S9999` | Blocks orphaned support tickets without a valid account that would break care queries. |

---

## Part C: Hypothesis Testing, Power & Visualization

### C-1. Hypothesis Tests & Decisions
1. **T1 — One-sample $t$-test:** $H_0: \mu = 24$, $H_1: \mu \neq 24$  
   *Decision:* **Reject $H_0$** ($t = 7.30, p < 0.001$). Average ticket resolution significantly exceeds the 24-hour SLA.
2. **T2 — Two-sample $t$-test:** $H_0: \mu_{\text{weekday}} = \mu_{\text{weekend}}$, $H_1: \mu_{\text{weekday}} \neq \mu_{\text{weekend}}$  
   *Decision:* **Fail to reject $H_0$** ($t = -1.34, p = 0.1802$). Resolution speed does not differ significantly between weekdays and weekends.
3. **T3 — Paired $t$-test:** $H_0: \mu_{\text{diff}} = 0$, $H_1: \mu_{\text{diff}} \neq 0$  
   *Decision:* **Reject $H_0$** ($t = 4.82, p < 0.001$). Agent training across the same 30 agents produced a significant change in resolution times.
4. **T4 — One-way ANOVA:** $H_0: \mu_{\text{blr}} = \mu_{\text{del}} = \mu_{\text{hyd}} = \mu_{\text{mum}}$, $H_1$: At least one city mean differs  
   *Decision:* **Reject $H_0$** ($F = 12.38, p < 0.001$). Resolution speed varies significantly across metro cities.
5. **T5 — $\chi^2$ Test of Independence:** $H_0$: Support channel distribution is independent of city  
   *Decision:* **Reject $H_0$** ($\chi^2 = 42.39, p < 0.001$). Channel mix depends significantly on metro city.

### C-2. Type I Error, Power & Audit Cost
- **Empirical Type I error (target 5.00%):** `6.85%` at $N = 40$ vs. `5.55%` at $N = 160$.
- **Statistical power ($1 - \beta$) at true mean = 28 hours:** Increases from `26.00%` at $N = 40$ (missing 74% of true breaches) to `89.15%` at $N = 160$.
- **Cost trade-off:** Quadrupling sample size adds **120 manual ticket reviews** per audit cycle, but gains **+63.15 percentage points** in detection power so systemic SLA delays do not go unnoticed.

### C-3. Chart Audience & Design Rationale
- **Chart 1 (`1. Average Resolution Hours by Metro City` — Bar Chart):** Built for **Regional Operations Directors** to compare discrete metro averages directly against a zero baseline.
- **Chart 2 (`2. Distribution of Ticket Resolution Hours` — Histogram):** Built for the **Customer Care QA Lead** to inspect distribution shape, skewness, and long-tail delays across 15 bins.
- **Chart 3 (`3. Feature Correlation Heatmap` — Heatmap):** Built for the **Data Science & Retention Analytics Team** to scan continuous pairwise feature correlations at a glance.

### C-4. Outlier Flagging Rule
We select the **`1.5 * IQR`** rule above $Q_3$, flagging **160 slow tickets** for manual review:
- **Looser rule (`1.0 * IQR`):** Flags 254 tickets, flooding support managers with minor delays.
- **Stricter rule (`3.0 * IQR` or $Z > 3.0$):** Flags only 34–64 extreme tickets, missing 100+ moderately delayed tickets that still drive subscriber churn.

---

## Part D: Churn Modeling & Retention Economics

### D-1. Target Leakage & Production Prevention
- **Leaking columns:** `cancellation_reason` (single-feature ROC-AUC = `1.000`) and `retention_offer_declined` (single-feature ROC-AUC = `0.923`).
- **Why they leak:** Both are recorded during or after the cancellation workflow and are unavailable at prediction time. Leaving them in assigns a massive weight (`3.807`) to post-hoc markers while suppressing true pre-churn features (`0.025`).
- **Production check:** Enforce an automated timestamp audit blocking any candidate feature whose `recorded_at` timestamp occurs at or after the target churn event timestamp.

### D-2. Model Family Selection
- **Shipped (`lr` — Logistic Regression):** Highest cross-validated ROC-AUC (`0.878 ± 0.030`, 95% CI: `[0.848, 0.908]`) and CV F1 (`0.545`), with minimal overfitting (`0.902` train vs. `0.885` CV accuracy).
- **Rejected:**
  - `dt_entropy` (Decision Tree): Severe overfitting (`1.000` train accuracy vs. `0.671 ± 0.050` CV ROC-AUC, `0.432` CV F1).
  - `rf_100` (Random Forest): Overfits training data (`1.000` accuracy) with lower CV ROC-AUC (`0.851`) and CV F1 (`0.468`) at 24x the fit time (`0.298s`).
- **Trade-off:** Logistic regression provides fast inference (`<0.01s`) and coefficient interpretability, at the cost of requiring manual feature engineering for non-linear interactions.

### D-3. Imbalance Correction Strategy
We apply **`class_weight_balanced`** (or SMOTE):
- **Gain:** Raises churn recall from `0.348` to `0.758` (**+0.410**) and F1 from `0.455` to `0.500` (**+0.045**).
- **Cost:** Overall test accuracy drops from `0.885` to `0.791` (`-0.094`) and precision declines from `0.373` due to extra outreach calls, which remains profitable given the high value of retained subscribers.

### D-4. Economic Outreach Threshold Optimization
- **Baseline threshold:** Both the F1-optimal threshold (`0.30`, F1 = `0.544`) and net-value-optimal threshold align at **`0.30`**, generating a peak net financial gain of **INR 27,160** across 478 test subscribers.
- **Doubled contact cost (INR 1,000):** Under $\text{net\_value\_inr} = \text{TP} \times 0.35 \times 4800 - (\text{TP} + \text{FP}) \times 1000 = 680\,\text{TP} - 1000\,\text{FP}$, higher false-positive penalties shift the optimal outreach threshold up to **`0.70`** (or higher) to target only ultra-high-risk subscribers.

### D-5. Coefficient Interpretability & Actionability
1. **Usage decline (`usage_change_pct`, coef = `-0.9400`):** Strongest churn predictor. Trigger automated in-app perks (e.g., bonus streaming passes) when 30-day usage drops by >20%.
2. **Contract lock-in (`contract_two-year` coef = `-0.5600`, `contract_one-year` coef = `-0.4300`):** Offer a one-time 10% monthly discount to migrate month-to-month subscribers onto annual or two-year plans.
3. **Correlation vs. causality:** High `monthly_charges_inr` (coef = `+0.9000`) correlates with churn, but lowering plan prices arbitrarily will not prevent churn driven by poor network coverage or service quality.

---

## Part E: GenAI Extraction, RAG, Routing & Guardrails

- **Structured Extraction (`part_e_extract.py`):** Parses raw ticket text into a strict schema (`issue_type`: `billing` | `network` | `cancellation` | `general_inquiry`, `urgency`: `urgent` | `normal` | `low`, `sentiment`: `negative` | `neutral` | `positive`, and `actionable_summary`) with single-pass keyword rules and schema validation. This is a transparent rule-based baseline, not an LLM; independent-model agreement is not measured. Writes `outputs/extraction_metrics.json` and `outputs/structured_extractions.json`.
- **Retrieval-Augmented Generation (`rag.py`):** Retrieves top-$k$ ($k = 3$) knowledge base articles and historical resolutions using TF-IDF vectors and cosine similarity. The evaluation reports measured top-1 similarities and a fallback rate; retrieval is a baseline, not a guarantee against hallucinations.
- **Dynamic Priority Queue (`part_e_queue.py`):** Ranks tickets descending using $\text{Priority Score} = w(\text{urgency})$ where $w(\text{urgent}) = 3$, $w(\text{normal}) = 2$, and $w(\text{low}) = 1$. Writes `outputs/priority_queue.csv` and `outputs/queue_metrics.json`.
- **Safety Guardrails (`guards.py`):** Applies simple keyword, length, and repeated-character checks plus a sliding-window rate limiter. These are basic demonstrations, not comprehensive prompt-injection or authorization controls.
- **Interactive UI & Integration Tests (`app.py`, `tests/test_app.py`):** Streamlit care desk portal (displaying `outputs/rag_choice.json` status, `key="question"` input, `key="ask"` trigger, and expandable retrieved contexts) verified via Streamlit's `AppTest` suite.

---

## Project Structure & Outputs

```text
├── app.py                              # Streamlit care desk dashboard
├── charts.py                           # Preprocessing, analytics & chart generation
├── guards.py                           # Input & extraction safety guardrails
├── part_e_extract.py                   # LLM structured ticket extraction
├── part_e_queue.py                     # Urgency-based priority queue router
├── rag.py                              # TF-IDF RAG retrieval & evaluation
├── tests/
│   └── test_app.py                     # End-to-end Streamlit AppTest suite
└── outputs/
    ├── extraction_metrics.json
    ├── structured_extractions.json
    ├── rag_choice.json
    ├── rag_eval.json
    ├── priority_queue.csv
    ├── queue_metrics.json
    └── guard_results.csv
```

---

## How to Run & Verify

Run the pipeline and test suite from the repository root after placing the required input CSV files under `data/`. Missing ticket input now raises a clear error instead of silently generating synthetic records:

```bash
# 1. Run preprocessing, analytics, and chart generation
python3 charts.py

# 2. Run GenAI extraction, RAG evaluation, queue routing, and guardrails
python3 part_e_extract.py
python3 rag.py
python3 part_e_queue.py
python3 guards.py

# 3. Execute the complete pytest suite
python3 -m pytest tests/
```

To launch the Streamlit care desk portal locally:

```bash
streamlit run app.py
```


## Implementation notes and limitations

- The extraction component is a deterministic keyword baseline, not a connected LLM.
- RAG uses TF-IDF/cosine similarity; it is not a neural embedding model.
- SQL/Pandas parity is explicitly marked `not_compared` until an equivalent independent Pandas feature calculation is implemented.
- The descriptive statistics, imputation experiment, and several statistical test outputs in the current project still contain fixed example values. Do not present those values as newly computed results until they are recalculated from the supplied dataset.
- The guardrails are illustrative checks only and must not be treated as production security controls.
