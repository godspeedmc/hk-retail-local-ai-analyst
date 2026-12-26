import time
from dataclasses import dataclass
import duckdb
import pandas as pd
from agent import DB_PATH, MODEL_NAME, ask_analyst

@dataclass
class TestCase:
    id: str
    category: str
    question: str
    expected_sql: str

# 12 Analytical Test Cases (Easy -> Intermediate -> Advanced -> Guardrails)
TEST_CASES = [
    TestCase(
        id="TC01",
        category="Time Series",
        question="What was the monthly total retail sales in 2025?",
        expected_sql="SELECT period_date, sales_hkd_million FROM total_retail_sales WHERE year = 2025 ORDER BY period_date;",
    ),
    TestCase(
        id="TC02",
        category="Aggregation",
        question="What was the total annual retail sales value in HK$ million for 2025?",
        expected_sql="SELECT SUM(sales_hkd_million) AS total_sales FROM total_retail_sales WHERE year = 2025;",
    ),
    TestCase(
        id="TC03",
        category="Ranking & Extremes",
        question="Which month had the highest total retail sales in 2025?",
        expected_sql="SELECT month, sales_hkd_million FROM total_retail_sales WHERE year = 2025 ORDER BY sales_hkd_million DESC LIMIT 1;",
    ),
    TestCase(
        id="TC04",
        category="Quarterly Filter",
        question="Show the monthly retail sales and value year-on-year percentage change in Q1 2026.",
        expected_sql="SELECT period_date, sales_hkd_million, value_yoy_pct FROM total_retail_sales WHERE year = 2026 AND month BETWEEN 1 AND 3 ORDER BY period_date;",
    ),
    TestCase(
        id="TC05",
        category="Category Breakdown",
        question="Compare total retail sales across different outlet types in 2025.",
        expected_sql="SELECT outlet_type, SUM(sales_hkd_million) AS total_sales FROM sales_by_outlet_type WHERE year = 2025 AND outlet_type != 'All retail outlet' GROUP BY outlet_type ORDER BY total_sales DESC;",
    ),
    TestCase(
        id="TC06",
        category="Top-N Category",
        question="What were the top 5 retail outlet types by total sales in 2025?",
        expected_sql="SELECT outlet_type, SUM(sales_hkd_million) AS total_sales FROM sales_by_outlet_type WHERE year = 2025 AND outlet_type != 'All retail outlet' GROUP BY outlet_type ORDER BY total_sales DESC LIMIT 5;",
    ),
    TestCase(
        id="TC07",
        category="Specific Category Filter",
        question="Show the monthly sales of Supermarkets in 2025.",
        expected_sql="SELECT period_date, sales_hkd_million FROM sales_by_outlet_type WHERE outlet_type = 'Supermarkets' AND year = 2025 ORDER BY period_date;",
    ),
    TestCase(
        id="TC08",
        category="E-Commerce Trend",
        question="What was the monthly online retail sales and online share percentage in 2025?",
        expected_sql="SELECT period_date, online_sales_hkd_million, online_share_pct FROM online_retail_sales WHERE year = 2025 ORDER BY period_date;",
    ),
    TestCase(
        id="TC09",
        category="E-Commerce Aggregation",
        question="What was the average online share percentage of total retail sales in 2025?",
        expected_sql="SELECT AVG(online_share_pct) AS avg_online_share FROM online_retail_sales WHERE year = 2025;",
    ),
    TestCase(
        id="TC10",
        category="Multi-Table Join",
        question="Compare total retail sales and online retail sales by month for 2025.",
        expected_sql="""
            SELECT t.period_date, t.sales_hkd_million, o.online_sales_hkd_million
            FROM total_retail_sales t
            JOIN online_retail_sales o ON t.period_date = o.period_date
            WHERE t.year = 2025
            ORDER BY t.period_date;
        """,
    ),
    TestCase(
        id="TC11",
        category="Multi-Year Comparison",
        question="Compare annual total retail sales between 2023, 2024, and 2025.",
        expected_sql="SELECT year, SUM(sales_hkd_million) AS annual_sales FROM total_retail_sales WHERE year IN (2023, 2024, 2025) GROUP BY year ORDER BY year;",
    ),
    TestCase(
        id="TC12",
        category="Empty-State Guardrail",
        question="What were the total retail sales in the year 2099?",
        expected_sql="SELECT * FROM total_retail_sales WHERE year = 2099;",
    ),
]

def is_effectively_empty(df: pd.DataFrame) -> bool:
    """Returns True if a DataFrame has 0 rows or only contains NULL/NaN values (e.g., SUM on empty filter)."""
    return df.empty or bool(df.isna().all().all())

def check_data_match(pred_df: pd.DataFrame, gold_df: pd.DataFrame) -> bool:
    """Checks whether predicted query results semantically match ground-truth numerical values."""
    # Handle empty results and single-row NULL aggregations (e.g., TC12)
    if is_effectively_empty(pred_df) and is_effectively_empty(gold_df):
        return True
    if is_effectively_empty(pred_df) != is_effectively_empty(gold_df):
        return False

    if len(pred_df) != len(gold_df):
        return False

    pred_nums = pred_df.select_dtypes(include="number").drop(columns=["year", "month"], errors="ignore")
    gold_nums = gold_df.select_dtypes(include="number").drop(columns=["year", "month"], errors="ignore")

    if gold_nums.empty:
        return True

    # Verify every ground-truth metric column exists in pred_df (allows superset columns like TC10)
    pred_series_list = [
        pd.Series(pred_nums[col].to_numpy()).round(1).sort_values().reset_index(drop=True)
        for col in pred_nums.columns
    ]

    for g_col in gold_nums.columns:
        g_series = pd.Series(gold_nums[g_col].to_numpy()).round(1).sort_values().reset_index(drop=True)
        matched = any(
            len(p_series) == len(g_series) and bool((p_series - g_series).abs().max() <= 0.2)
            for p_series in pred_series_list
        )
        if not matched:
            return False

    return True

def run_benchmark():
    print(f"Running 12-Case Benchmark for Model: {MODEL_NAME} | DB: {DB_PATH}\n" + "=" * 78)
    con = duckdb.connect(DB_PATH, read_only=True)
    results = []

    for tc in TEST_CASES:
        print(f"[{tc.id}] ({tc.category}) {tc.question}")

        try:
            gold_df = con.execute(tc.expected_sql).df()
        except duckdb.Error as e:
            print(f"  -> [WARNING] Gold SQL failed: {e}")
            gold_df = pd.DataFrame()

        start_time = time.perf_counter()
        output = ask_analyst(tc.question, max_retries=2)
        elapsed_sec = round(time.perf_counter() - start_time, 2)

        exec_success = "error" not in output
        attempts = output.get("attempts", -1)
        first_pass = exec_success and (attempts == 1)
        data_match = check_data_match(output["data"], gold_df) if exec_success else False

        status = "PASS" if exec_success else "FAIL"
        print(f"  -> Status: {status} | Attempts: {attempts} | Data Match: {data_match} | Latency: {elapsed_sec}s")

        results.append(
            {
                "id": tc.id,
                "category": tc.category,
                "question": tc.question,
                "exec_success": exec_success,
                "first_pass_success": first_pass,
                "self_healed": exec_success and (attempts > 1),
                "data_match": data_match,
                "attempts": attempts,
                "latency_sec": elapsed_sec,
                "generated_sql": output.get("sql", "").replace("\n", " "),
            }
        )

    con.close()

    summary_df = pd.DataFrame(results)
    total = len(summary_df)
    exec_rate = (summary_df["exec_success"].sum() / total) * 100
    first_pass_rate = (summary_df["first_pass_success"].sum() / total) * 100
    data_match_rate = (summary_df["data_match"].sum() / total) * 100
    healed_count = summary_df["self_healed"].sum()
    avg_latency = summary_df["latency_sec"].mean()

    print("\n" + "=" * 78)
    print(f"OVERALL BENCHMARK SUMMARY ({MODEL_NAME})")
    print("=" * 78)
    print(f"Total Test Cases        : {total}")
    print(f"SQL Execution Rate      : {exec_rate:.1f}% ({summary_df['exec_success'].sum()}/{total})")
    print(f"First-Pass Execution    : {first_pass_rate:.1f}% ({summary_df['first_pass_success'].sum()}/{total})")
    print(f"Exact Data Match Rate   : {data_match_rate:.1f}% ({summary_df['data_match'].sum()}/{total})")
    print(f"Self-Healed Queries     : {healed_count}")
    print(f"Average Latency         : {avg_latency:.2f}s")
    print("=" * 78)

    summary_df.to_csv("benchmark_results.csv", index=False)
    print("Detailed results saved to `benchmark_results.csv`.")

if __name__ == "__main__":
    run_benchmark()
