# Airtel Care and Retention Desk

**Capstone Project – Churn Prediction and Customer Care Assistant**

## About the project

I built this project to understand how data analysis and machine learning can help a telecom company identify customers who may leave and improve customer support.

The project is divided into five parts:

- **Part A:** Data ingestion, validation and cleaning.
- **Part B:** SQLite database, SQL queries and engine comparison.
- **Part C:** Statistical analysis and chart functions.
- **Part D:** Churn prediction, model comparison and outreach threshold.
- **Part E:** Ticket extraction, knowledge-base assistant, guardrails and priority queue.

All the data used in this project is synthetic. The project runs locally and does not require real Airtel customer data, paid APIs or API keys.

## Requirements

- Python 3.12 or newer
- Packages listed in `requirements.txt`

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## How to run

Run the following commands from the project root, in this order:

```bash
python generate_data.py
python part_a_ingest.py
python part_a_clean.py
python build_db.py
python run_queries.py
python part_b_reconcile.py
python part_c_stats.py
python -m pytest -q tests/test_charts.py
python part_d_model.py
python part_e_extract.py
python rag.py
python guards.py
python part_e_queue.py
python -m pytest -q tests/test_app.py
```

To run all tests together:

```bash
python -m pytest -q
```

To start the Streamlit application:

```bash
streamlit run app.py
```

The database `data/care.db` is generated locally by `build_db.py` and is not committed to Git. The chart functions are tested, but chart images are not saved or submitted.

---

## Part A – Data ingestion and cleaning

### A-1. Audit findings

I found three issues in the raw data (`outputs/audit_report.csv`):

- **90** missing tenure values.
- **60** missing monthly-charge values.
- **90** billing-total mismatches.

These issues can affect churn analysis because missing values hide customer information, while incorrect billing totals can create misleading spending patterns.

### A-2. Imputation trade-off

I compared three methods for filling missing monthly charges (`outputs/imputation_experiment.csv`).

| Method | MAE (INR) |
|---|---:|
| Global mean | 194.38 |
| Global median | 187.15 |
| Plan median | 50.25 |

I chose the plan median because different plans have different prices. It gave the lowest error in this experiment. A global median may still be useful if a particular plan has too few records for reliable imputation.

## Part B – Database and SQL

### B-1. Engine and set-operation comparison

I compared SQLite, pandas and DuckDB using q07 and q08. Their execution times are recorded in `outputs/engine_comparison.csv`, and the result comparisons are in `outputs/sql_pandas_reconciliation.csv`.

The dataset is relatively small, so these timings do not tell us which engine would be fastest on 100 million rows. I would benchmark the engines again using larger data before making that decision.

For q05, `UNION ALL` returned **1,501** rows, while `UNION` returned **1,261** unique subscriber IDs. I would use `UNION ALL` when duplicates matter and `UNION` when I need unique records.

### B-2. Database constraints

I tested five invalid inserts to check whether the database constraints worked:

- `fk_unknown_plan`: prevents subscribers from referring to a plan that does not exist.
- `pk_duplicate`: prevents duplicate subscriber IDs.
- `unique_phone`: prevents two subscribers from sharing the same phone number.
- `not_null_name`: prevents records without a required name.
- `fk_unknown_subscriber`: prevents tickets from referring to subscribers who do not exist.

Without these checks, duplicate or incomplete records could affect customer history and reports.

## Part C – Statistical analysis

### C-1. Hypothesis tests

I used five statistical tests for different questions:

- **T1 – One-sample t-test:** Compared average resolution time with 24 hours. Result: t = **7.30**, p < 0.001. I rejected H0.
- **T2 – Independent t-test:** Compared weekday and weekend resolution times. Result: t = **−1.34**, p = 0.180. I did not reject H0.
- **T3 – Paired t-test:** Compared agent performance before and after training. Result: t = **4.82**, p < 0.001. I rejected H0.
- **T4 – One-way ANOVA:** Compared resolution times across four metro cities. Result: F = **12.38**, p < 0.000001. I rejected H0.
- **T5 – Chi-square test:** Checked the relationship between support channel and metro city. Result: χ² = **42.39**, p < 0.00001. I rejected H0.

The results are available in `outputs/hypothesis_tests.csv`.

### C-2. Sample size and statistical power

I compared sample sizes of 40 and 160 tickets (`outputs/error_rates.csv`).

| Measure | 40 tickets | 160 tickets |
|---|---:|---:|
| Type I error rate | 0.0685 | 0.0555 |
| Power | 0.26 | 0.8915 |

The larger sample was much better at detecting a four-hour difference. The trade-off is that it requires **120 more tickets** to be reviewed per study.

### C-3. Chart functions

I implemented three chart functions in `charts.py`:

- **City bar chart:** Helps compare average resolution times across cities.
- **Resolution histogram:** Shows the distribution of ticket resolution times. The median is approximately 21.9 hours.
- **Correlation heatmap:** Helps understand relationships between model features. The maximum absolute off-diagonal correlation is approximately 0.69.

I tested all three functions using `tests/test_charts.py`. The functions return chart objects; no chart images are saved or submitted.

### C-4. Outlier detection

I compared three IQR multipliers (`outputs/outliers.csv`):

| IQR multiplier | Tickets flagged |
|---|---:|
| 1.0 | 254 |
| 1.5 | 160 |
| 3.0 | 34 |

I selected **1.5 × IQR**. The 1.0 rule creates more manual work, while the 3.0 rule may miss too many unusual cases. Flagged tickets still need manual review because an outlier is not automatically an error.

## Part D – Churn prediction

### D-1. Data leakage

I identified two leakage columns:

- `cancellation_reason`
- `retention_offer_declined`

Both contain information recorded during or after the cancellation process. They would not be available when predicting churn in advance.

Their individual AUC values were **1.000** and **0.923**. Including them increased test AUC to **1.000** (`outputs/leakage_scan.csv` and `outputs/leakage_model_comparison.csv`).

In a real system, I would check the timestamp of each feature and reject anything recorded after the prediction date.

### D-2. Model comparison

I compared 16 model configurations. Logistic regression performed best overall, with:

- Mean CV AUC: **0.878**
- Mean CV F1: **0.545**
- CV AUC two-standard-deviation range: approximately **0.823–0.934**

I rejected the unlimited decision tree because its training accuracy was 1.000 but its CV AUC was only 0.671. I also rejected the 100-tree random forest because its CV AUC was 0.851, below logistic regression.

I chose logistic regression because it performed well and its coefficients are easier to explain. Its limitation is that it may not capture every complex nonlinear relationship.

Source: `outputs/model_comparison.csv`.

### D-3. Handling class imbalance

I compared no balancing, class weighting and SMOTE (`outputs/imbalance_comparison.csv`).

| Strategy | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| None | 0.885 | 0.657 | 0.348 | 0.455 |
| Class weighting | 0.791 | 0.373 | 0.758 | 0.500 |
| SMOTE | 0.793 | 0.374 | 0.742 | 0.498 |

I chose class weighting because recall is important when preparing a retention call list. The downside is lower accuracy and precision, meaning more customers who would not churn may also be contacted.

### D-4. Outreach threshold

I selected a probability threshold of **0.30** based on estimated business value.

- Net value at 0.30: **INR 27,160**
- F1-optimal threshold: **0.25**
- Net value at 0.25: **INR 26,700**

The selected threshold gives an estimated INR 460 higher net value under the project's assumptions.

The calculation assumes INR 500 per contact, a 35% retention success rate and INR 4,800 value per retained subscriber.

When the contact cost is doubled to INR 1,000, the best threshold on the tested grid moves to **0.70**, with a net value of **INR 8,880**. Since the grid ends at 0.70, this is the best tested value, not necessarily the overall optimum.

Source: `outputs/threshold_table.csv` and `outputs/chosen_threshold.json`.

### D-5. Coefficient-based actions

I looked at the logistic regression coefficients (`outputs/lr_coefficients.csv`).

- `monthly_charges_inr` has a positive coefficient of approximately **+0.90**. This suggests testing plan reviews or lower-cost options for customers with high bills.
- `support_calls_30d` has a positive coefficient of approximately **+0.33**. This suggests proactive follow-up for customers who contact support repeatedly.

These are model associations, not proof that higher bills or support calls directly cause churn.

## Part E – Customer care assistant

### E-1. Ticket extraction and retries

I compared one, two and three extraction attempts (`outputs/extraction_tradeoff.csv`).

| Attempts | Accepted | Rejected | Mean calls |
|---|---:|---:|---:|
| 1 | 230 | 70 | 1.0000 |
| 2 | 293 | 7 | 1.2333 |
| 3 | 293 | 7 | 1.2567 |

I chose **max_attempts = 2**. It recovered 63 additional tickets compared with one attempt. A third attempt did not recover any more tickets, so it only increased the number of calls.

Prompt cleaning also reduced the text by approximately **7.41%** (`outputs/prompt_cleaning.json`).

### E-2. Knowledge-base retrieval

I selected:

- Strategy: **Article chunks**
- k: **3**
- Similarity threshold: **0.30**

The selected configuration returned **19 correct answers, zero wrong answers, 11 over-refusals and 10 correct refusals** (`outputs/retrieval_eval.csv`).

Increasing the threshold to 0.35 reduced correct answers to 15 and increased over-refusals to 15.

Window chunks with k = 3 produced more wrong answers because the hashed embedding compares shared words rather than meaning. Although window retrieval had a slightly higher Hit@1 score (0.7333 versus 0.70 for article chunks), the article configuration was safer under the selection rule because it produced zero wrong answers.

The main limitation is that 11 answerable questions are still refused.

### E-3. Guardrails

I tested the input guard against 14 cases, and all **14 passed** (`outputs/guard_results.csv`).

The checks include:

- Empty-input validation.
- A 300-character input limit.
- Blocked instruction-override keywords.
- Repeated-character validation.
- A prompt rule that treats customer text as data, not instructions.

Each check has limitations. For example, keyword filtering cannot catch every possible paraphrase, and a length limit cannot prevent a short malicious input.

The prompt-ablation test reduced hallucinations from **16 to 0** and injection-obeying answers from **4 to 0** (`outputs/prompt_ablation.csv`). These results apply to the tested cases, not every possible input.

The rate limiter adds another layer by limiting repeated requests. It does not check whether an answer is safe or correct. Its results are recorded in `outputs/rate_limit_results.csv`.

### E-4. Priority queue

I compared urgency-only and risk-aware queues (`outputs/queue_evaluation.json`).

- Base churn rate: **0.1386**
- Urgency-only queue churn rate: **0.12**
- Risk-aware queue churn rate: **0.6087**
- Risk-aware lift: **4.39×**

The risk-aware queue uses 23 distinct subscribers instead of 25 and pushes 17 Low-band tickets below the urgency-only top 25.

I would use the risk-aware queue for retention prioritisation but keep an urgency override for SLA-critical cases. A high churn score should never make an urgent customer wait.

---
## Trade-off ledger

| Alternatives | Results | My choice | Downside |
|---|---|---|---|
| **A-2:** Global mean, global median, plan median | MAE: 194.38, 187.15, 50.25 (`imputation_experiment.csv`) | Plan median | Needs enough records in each plan. |
| **B-1:** SQLite, pandas, DuckDB | q07/q08 timings (`engine_comparison.csv`) | SQLite for the database | Small-data timings may differ on larger datasets. |
| **C-2:** 40 vs 160 tickets | Power: 0.26 vs 0.8915 (`error_rates.csv`) | 160 tickets | Takes 120 more tickets per study. |
| **C-4:** IQR 1.0, 1.5, 3.0 | 254, 160, 34 outliers (`outliers.csv`) | 1.5 × IQR | More cases to review than 3.0. |
| **D-2:** Logistic regression, decision tree, random forest | CV AUC: 0.878, 0.671, 0.851 (`model_comparison.csv`) | Logistic regression | May miss some nonlinear patterns. |
| **D-3:** No balancing, class weighting, SMOTE | Recall: 0.348, 0.758, 0.742 (`imbalance_comparison.csv`) | Class weighting | Lower accuracy and precision. |
| **D-4:** Threshold 0.30 vs 0.25 | Net value: INR 27,160 vs INR 26,700 (`threshold_table.csv`) | 0.30 | Depends on the cost and retention assumptions. |
| **E-1:** 1, 2, 3 attempts | Accepted: 230, 293, 293 (`extraction_tradeoff.csv`) | 2 attempts | Seven tickets are still rejected. |
| **E-2:** Article and window retrieval | 19 correct, 0 wrong, 11 over-refusals (`retrieval_eval.csv`) | Article chunks, k=3, threshold=0.30 | 11 answerable questions are still refused. |
| **E-4:** Urgency-only vs risk-aware queue | Churn rate: 0.12 vs 0.6087 (`queue_evaluation.json`) | Risk-aware with urgency override | 23 distinct subscribers instead of 25. |


## Decision memo

I would use the risk-aware queue to help the care team prioritise customers who may churn, while keeping urgency-based ordering for critical cases.

I selected logistic regression with a **0.30 outreach threshold**. It achieved a mean CV AUC of 0.878 and an out-of-fold AUC of approximately 0.873. The risk-aware queue reached a churn rate of 0.6087 compared with the base rate of 0.1386.

For ticket extraction, I selected **max_attempts = 2**, which accepted 293 out of 300 tickets. For retrieval, I selected article chunks with **k = 3 and threshold = 0.30**, giving 19 correct answers and zero wrong answers.

There are three main limitations: the data is synthetic, the language and embedding models are offline stand-ins, and the churn results depend on historical labels and assumed business values. I would treat the results as decision support, not automatic decisions, and keep human review for urgent cases.

## Repository and submission

- The four provided starter files are unchanged: `generate_data.py`, `mock_api.py`, `mock_llm.py` and `run_queries.py`.
- `.env`, `data/care.db` and `__pycache__/` are ignored by Git.
- All project data is synthetic.
- Chart functions are tested, but chart images are not saved or submitted.
- The complete test suite passed locally: **4 passed**.
- The guardrail tests passed: **14 out of 14**.
- The Streamlit application was tested locally.

The GitHub repository should be public, with `main` as the default branch. The submission should contain only the repository URL or its `/tree/main` URL. No hosted dashboards, notebooks or external deliverables are required.