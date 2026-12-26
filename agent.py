import re
from typing import Literal, Optional
import duckdb
import pandas as pd
from ollama import Client
from pydantic import BaseModel, Field

DB_PATH = "data/hk_retail.duckdb"
MODEL_NAME = "qwen3.5:2b"
client = Client(host="http://127.0.0.1:11434", timeout=90.0)

TABLE_DESCRIPTIONS = {
    "total_retail_sales": "Overall Hong Kong monthly total retail sales (all outlets combined).",
    "sales_by_outlet_type": "Monthly retail sales broken down by retail outlet category (contains sales_hkd_million directly).",
    "online_retail_sales": "Monthly Hong Kong online / e-commerce retail sales only.",
}

class SQLPlan(BaseModel):
    thought: str = Field(description="Brief 1-sentence reasoning for which single table and columns to use.")
    sql: str = Field(description="Single valid DuckDB SELECT query without semicolons or markdown.")
    chart_type: Literal["line", "bar", "table"] = Field(
        description="Use 'line' for time trends, 'bar' for category comparisons, 'table' for single numbers."
    )
    x_col: Optional[str] = Field(default=None, description="Column name for X-axis (if line or bar).")
    y_col: Optional[str] = Field(default=None, description="Column name for Y-axis (if line or bar).")

def get_database_context(db_path: str) -> str:
    """Extracts compact table schemas, descriptions, and sample values for 2B models."""
    con = duckdb.connect(db_path, read_only=True)
    tables = [row[0] for row in con.execute("SHOW TABLES").fetchall()]
    context_parts = []

    for table in tables:
        desc = TABLE_DESCRIPTIONS.get(table, "")
        cols = con.execute(f"DESCRIBE {table}").fetchall()
        col_defs = ", ".join([f"{c[0]} ({c[1]})" for c in cols])

        sample_cols = [c[0] for c in cols[:6]]
        cols_sql = ", ".join(sample_cols)
        sample_df = con.execute(f"SELECT {cols_sql} FROM {table} LIMIT 1").df()
        sample_str = sample_df.to_dict(orient="records")[0] if not sample_df.empty else "{}"

        distinct_notes = []
        for col_name, col_type in [(c[0], c[1]) for c in cols]:
            if "VARCHAR" in col_type.upper():
                vals = [
                    str(r[0])[:45]
                    for r in con.execute(
                        f"SELECT DISTINCT {col_name} FROM {table} WHERE {col_name} IS NOT NULL LIMIT 8"
                    ).fetchall()
                ]
                if vals:
                    distinct_notes.append(f"  - Sample `{col_name}` values: {vals}")

        block = f"Table `{table}` ({desc}):\nColumns: {col_defs}\nSample: {sample_str}"
        if distinct_notes:
            block += "\n" + "\n".join(distinct_notes)
        context_parts.append(block)

    con.close()
    return "\n\n---\n\n".join(context_parts)

def sanitize_sql(sql: str) -> str:
    """Cleans common 2B LLM SQL formatting quirks (extra semicolons, markdown fences)."""
    cleaned = re.sub(r"```(?:sql)?", "", sql, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r";\s*(LIMIT\b)", r" \1", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.split(";")[0].strip()
    return cleaned

def is_safe_readonly_sql(sql: str) -> bool:
    """Blocks any non-SELECT statements as a security guardrail."""
    if not re.match(r"^(SELECT|WITH)\b", sql, re.IGNORECASE):
        return False
    forbidden = r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|COPY)\b"
    return not bool(re.search(forbidden, sql, re.IGNORECASE))

def generate_sql_plan(question: str, schema_context: str, error_feedback: str = "") -> SQLPlan:
    """Calls Qwen3.5:2B via Ollama with few-shot examples and thinking disabled."""
    system_prompt = f"""You are a DuckDB SQL data analyst for Hong Kong Retail Sales data.
Write a single, read-only DuckDB SELECT query based ONLY on the schema below.

RULES:
1. Query ONLY ONE table whenever possible:
   - Overall retail sales -> `total_retail_sales`
   - Outlet category breakdowns -> `sales_by_outlet_type` (already has `sales_hkd_million`, NO JOIN needed!)
   - Online / e-commerce sales -> `online_retail_sales`
2. Do NOT use table aliases (like `t.` or `s.`) unless explicitly joining two tables.
3. When comparing outlet categories, exclude the aggregate row: `WHERE outlet_type != 'All retail outlet'`.
4. Filter time using `year` and `month` integers or `period_date` (DATE).
5. Do NOT include semicolons (`;`) anywhere in the SQL.

EXAMPLES:
Q: What was the monthly total retail sales trend in 2025?
SQL: SELECT period_date, sales_hkd_million FROM total_retail_sales WHERE year = 2025 ORDER BY period_date

Q: Compare retail sales across different outlet types in 2025.
SQL: SELECT outlet_type, SUM(sales_hkd_million) AS total_sales_hkd_m FROM sales_by_outlet_type WHERE year = 2025 AND outlet_type != 'All retail outlet' GROUP BY outlet_type ORDER BY total_sales_hkd_m DESC

Q: How did online retail sales perform in Q3 2025?
SQL: SELECT period_date, online_sales_hkd_million, online_share_pct FROM online_retail_sales WHERE year = 2025 AND month BETWEEN 7 AND 9 ORDER BY period_date

DATABASE SCHEMA:
{schema_context}
"""
    user_prompt = f"Question: {question}"
    if error_feedback:
        user_prompt += (
            f"\n\nYour previous SQL failed with this DuckDB error:\n{error_feedback}\n"
            "Fix the SQL query. Ensure every column prefix matches a table name or alias defined in FROM/JOIN."
        )

    response = client.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        format=SQLPlan.model_json_schema(),
        think=False,
        options={"temperature": 0.0, "num_ctx": 8192, "num_predict": 400},
    )
    return SQLPlan.model_validate_json(response["message"]["content"])

def summarize_results(question: str, sql: str, df: pd.DataFrame) -> str:
    """Generates a concise business takeaway from the executed query results."""
    if df.empty:
        return "No matching records were found for this query."

    preview = df.iloc[:10, :6].to_string(index=False)
    prompt = f"""User Question: {question}
Executed SQL: {sql}
Query Results:
{preview}

Write a clear, 2-sentence business summary of these numbers. Do not invent numbers not in the table."""

    response = client.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        think=False,
        options={"temperature": 0.2, "num_ctx": 8192, "num_predict": 200},
    )
    return response["message"]["content"].strip()

def ask_analyst(question: str, max_retries: int = 2) -> dict:
    """Main self-healing pipeline: Generate SQL -> Validate -> Execute -> Retry -> Summarize."""
    schema_context = get_database_context(DB_PATH)
    error_feedback = ""
    last_plan = None

    for attempt in range(max_retries + 1):
        try:
            plan = generate_sql_plan(question, schema_context, error_feedback)
            plan.sql = sanitize_sql(plan.sql)
            last_plan = plan
        except Exception as e:
            return {"error": f"LLM generation error: {str(e)}", "sql": ""}

        if not is_safe_readonly_sql(plan.sql):
            return {"error": "Blocked unsafe SQL query.", "sql": plan.sql}

        try:
            con = duckdb.connect(DB_PATH, read_only=True)
            result_df = con.execute(plan.sql).df()
            con.close()

            summary = summarize_results(question, plan.sql, result_df)
            return {
                "question": question,
                "thought": plan.thought,
                "sql": plan.sql,
                "chart_type": plan.chart_type,
                "x_col": plan.x_col,
                "y_col": plan.y_col,
                "data": result_df,
                "summary": summary,
                "attempts": attempt + 1,
            }
        except duckdb.Error as e:
            error_feedback = f"Failed SQL: {plan.sql}\nError Message: {str(e)}"
            print(f"[Retry {attempt + 1}/{max_retries}] DuckDB Error: {e}")

    return {
        "error": f"Failed after {max_retries + 1} attempts.",
        "last_error": error_feedback,
        "sql": last_plan.sql if last_plan else "",
    }

if __name__ == "__main__":
    sample_q = "Compare retail sales across different outlet types in 2025."
    output = ask_analyst(sample_q)
    print(output)
