# 📊 Local AI Data Analyst: Hong Kong Retail Sales Intelligence

A privacy-first, 100% local Text-to-SQL and automated business intelligence agent powered by **Qwen3.5:2B** (via Ollama), **DuckDB**, and **Streamlit**. Built to ingest, query, and visualize official Hong Kong Census and Statistics Department (C&SD) retail datasets with zero cloud API dependencies.

---

## 🏗️ System Architecture

```text
[C&SD Excel Datasets] ──► [etl.py (Unpivot & Normalize)] ──► [DuckDB OLAP Store]
                                                                     ▲
[Streamlit + Plotly UI] ◄── [Executive Summary & Chart] ◄── [agent.py (Qwen3.5:2B)]
                                     │                               │
                                     └─── Self-Healing Retry Loop ───┘
```

### Key Engineering Highlights
* **Deterministic Execution Pipeline:** Separates LLM reasoning from mathematical computation—`qwen3.5:2b` translates natural language into structured JSON (`SQLPlan`), while **DuckDB** executes exact OLAP aggregations in read-only mode.
* **Custom C&SD ETL Pipeline (`etl.py`):** Automatically parses multi-row hierarchical headers, strips provisional/revised statistical flags (`p`, `r`, `#`), unpivots wide 862-column cross-tabulations (`Table 620-67002`), and normalizes time dimensions into a clean 3-table relational schema.
* **Small-Model Grounding & Guardrails (`agent.py`):**
  * **Dynamic Schema & Value Injection:** Injects `DESCRIBE` metadata alongside distinct categorical values (`outlet_type`) to prevent entity hallucination.
  * **Structured Output Enforcement:** Uses Pydantic schemas with Ollama's native JSON mode (`think=False`, `temperature=0.0`) to eliminate markdown formatting errors.
  * **Self-Healing SQL Loop & Read-Only Security:** Blocks destructive DDL/DML statements via regex validation and feeds DuckDB parser/binder errors back to the model for automated self-correction (up to 2 retries).

---

## 📂 Dataset & Schema

Data sourced from the **Hong Kong Census and Statistics Department (C&SD)** via [DATA.GOV.HK](https://data.gov.hk):
1. **`total_retail_sales`** *(Table 620-67001)*: 264 monthly records of overall retail sales value (`HK$ million`), value index, volume index, and YoY % changes (2004–2026).
2. **`sales_by_outlet_type`** *(Table 620-67002)*: 6,600 monthly records across 25 retail outlet categories (e.g., Supermarkets, Jewellery & watches, Wearing apparel).
3. **`online_retail_sales`** *(Table 620-67031)*: 81 monthly records of e-commerce retail sales, non-store retailing, and online share % of total retail sales (2020–2026).

---

## 📈 Evaluation Benchmark (`qwen3.5:2b`)

Evaluated across **12 analytical test cases** (`eval.py`) covering time-series filtering, aggregations, category rankings, multi-table joins, and empty-state edge cases (full logs in [`benchmark_results.csv`](benchmark_results.csv)):

| Metric | Score | Notes |
| :--- | :--- | :--- |
| **SQL Execution Rate** | **100.0% (12/12)** | Every generated query executed cleanly in DuckDB |
| **First-Pass Execution** | **100.0% (12/12)** | Zero retries required after schema & few-shot grounding |
| **Exact Data Match Rate** | **100.0% (12/12)** | Verified numerically against ground-truth SQL queries |
| **Average End-to-End Latency** | **21.62s** | Includes SQL generation, DuckDB execution, and 2-sentence summary |

---

## 🚀 Quickstart

```bash
# 1. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Pull the local LLM via Ollama
ollama pull qwen3.5:2b

# 4. Build the local DuckDB database from C&SD Excel files
python etl.py

# 5. Launch the interactive Streamlit dashboard
streamlit run app.py

# 6. (Optional) Run the 12-case automated benchmark
python eval.py
```
