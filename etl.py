import re
from pathlib import Path
import duckdb
import pandas as pd

RAW_DIR = Path("data/raw")
DB_PATH = Path("data/hk_retail.duckdb")

def clean_numeric(val) -> float | None:
    """Strips C&SD footnote symbols (p, r, #, *) and commas, returning float or None."""
    if pd.isna(val):
        return None
    s = str(val).strip()
    if s in {"", "-", "N.A.", "n.a.", "..", "§"}:
        return None
    s = re.sub(r"[a-zA-Z#*()\[\]]", "", s).replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return None

def parse_month(val) -> int | None:
    """Converts 'Jan', 'Feb', ..., 'Dec' or '1'..'12' to integer 1..12; returns None for annual rows."""
    if pd.isna(val):
        return None
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return None
    dt = pd.to_datetime(s, format="%b", errors="coerce")
    if pd.notna(dt):
        return int(dt.month)
    num = pd.to_numeric(s, errors="coerce")
    if pd.notna(num) and 1 <= int(num) <= 12:
        return int(num)
    return None

def parse_67001(file_path: Path) -> pd.DataFrame:
    """Parses Table 620-67001_en.xlsx (Total Retail Sales) into monthly records."""
    raw = pd.read_excel(file_path, header=None, skiprows=5)
    raw = raw.iloc[:, :7].copy()
    raw.columns = [
        "year",
        "month_raw",
        "sales_hkd_million",
        "value_index",
        "value_yoy_pct",
        "volume_index",
        "volume_yoy_pct",
    ]
    raw["year"] = raw["year"].ffill()
    raw["year"] = pd.to_numeric(raw["year"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
    raw["month"] = raw["month_raw"].apply(parse_month)

    # Keep only valid monthly rows (excludes annual summary rows & bottom footnotes)
    df = raw.dropna(subset=["year", "month"]).copy()
    df["year"] = df["year"].astype(int)
    df["month"] = df["month"].astype(int)
    df["period_date"] = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1))

    metric_cols = ["sales_hkd_million", "value_index", "value_yoy_pct", "volume_index", "volume_yoy_pct"]
    for col in metric_cols:
        df[col] = df[col].apply(clean_numeric)

    return df[["period_date", "year", "month"] + metric_cols].sort_values("period_date").reset_index(drop=True)

def parse_67031(file_path: Path) -> pd.DataFrame:
    """Parses Table 620-67031_en.xlsx (Online Retail Sales) into monthly records."""
    raw = pd.read_excel(file_path, header=None, skiprows=6)
    raw = raw.iloc[:, :11].copy()
    raw.columns = [
        "year",
        "month_raw",
        "online_sales_hkd_million",
        "online_share_pct",
        "online_yoy_pct",
        "non_store_sales_hkd_million",
        "non_store_share_pct",
        "non_store_yoy_pct",
        "other_retail_online_sales_hkd_million",
        "other_retail_online_share_pct",
        "other_retail_online_yoy_pct",
    ]
    raw["year"] = raw["year"].ffill()
    raw["year"] = pd.to_numeric(raw["year"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
    raw["month"] = raw["month_raw"].apply(parse_month)

    df = raw.dropna(subset=["year", "month"]).copy()
    df["year"] = df["year"].astype(int)
    df["month"] = df["month"].astype(int)
    df["period_date"] = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1))

    metric_cols = [c for c in raw.columns if c not in {"year", "month_raw"}]
    for col in metric_cols:
        df[col] = df[col].apply(clean_numeric)

    return df[["period_date", "year", "month"] + metric_cols].sort_values("period_date").reset_index(drop=True)

def parse_67002(file_path: Path) -> pd.DataFrame:
    """Unpivots wide Table 620-67002_en.xlsx (Sales by Outlet Type) into a tidy long table."""
    raw = pd.read_excel(file_path, header=None)

    # Row 2 has Year, Row 3 has Month, Row 5 has sub-metric ('HK$ million', 'Index', 'Year-on-year % change')
    years = raw.iloc[2, 1:].ffill()
    months = raw.iloc[3, 1:]
    sub_metrics = raw.iloc[5, 1:].ffill()

    # Forward-fill month ONLY within each 3-column group belonging to the same month
    # (Annual columns have NaN in Row 3 across all 3 sub-metrics)
    filled_months = []
    current_month = None
    for idx in range(1, raw.shape[1]):
        m_val = raw.iloc[3, idx]
        sub_val = str(raw.iloc[5, idx]).strip().lower()
        if "hk$" in sub_val:
            current_month = parse_month(m_val)
        filled_months.append(current_month)

    # Data rows start at Row 7; Column 0 is 'Type of retail outlet'
    data_block = raw.iloc[7:].copy()
    # Stop before bottom footnote lines (where col 1 is NaN and col 0 has long notes)
    data_block = data_block[data_block[0].notna()].copy()
    data_block[0] = data_block[0].astype(str).str.strip()
    # Exclude footnote rows starting with symbols or notes
    data_block = data_block[~data_block[0].str.startswith(("Notes", "Note", "(", "*", "#"))]

    records = {}
    for col_offset, col_idx in enumerate(range(1, raw.shape[1])):
        yr_raw = years.iloc[col_offset]
        yr_match = re.search(r"(\d{4})", str(yr_raw))
        mo = filled_months[col_offset]
        if not yr_match or mo is None:
            continue  # Skip annual total columns

        yr = int(yr_match.group(1))
        sub = str(sub_metrics.iloc[col_offset]).strip().lower()
        if "hk$" in sub:
            metric_key = "sales_hkd_million"
        elif "index" in sub:
            metric_key = "value_index"
        elif "change" in sub or "%" in sub:
            metric_key = "value_yoy_pct"
        else:
            continue

        for _, row in data_block.iterrows():
            outlet = row[0]
            val = clean_numeric(row[col_idx])
            key = (yr, mo, outlet)
            if key not in records:
                records[key] = {
                    "year": yr,
                    "month": mo,
                    "outlet_type": outlet,
                    "sales_hkd_million": None,
                    "value_index": None,
                    "value_yoy_pct": None,
                }
            records[key][metric_key] = val

    df = pd.DataFrame(list(records.values()))
    df["period_date"] = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1))
    # Drop rows where all 3 metrics are NaN (e.g., footnote text rows)
    df = df.dropna(subset=["sales_hkd_million", "value_index", "value_yoy_pct"], how="all")

    cols = ["period_date", "year", "month", "outlet_type", "sales_hkd_million", "value_index", "value_yoy_pct"]
    return df[cols].sort_values(["period_date", "outlet_type"]).reset_index(drop=True)

def build_duckdb():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH))

    parsers = {
        "total_retail_sales": (RAW_DIR / "Table 620-67001_en.xlsx", parse_67001),
        "sales_by_outlet_type": (RAW_DIR / "Table 620-67002_en.xlsx", parse_67002),
        "online_retail_sales": (RAW_DIR / "Table 620-67031_en.xlsx", parse_67031),
    }

    for table_name, (excel_path, parser_fn) in parsers.items():
        if not excel_path.exists():
            print(f"[SKIP] File not found: {excel_path}")
            continue

        print(f"[PROCESSING] {excel_path.name} -> {table_name}...")
        clean_df = parser_fn(excel_path)

        con.execute(f"DROP TABLE IF EXISTS {table_name}")
        con.execute(f"CREATE TABLE {table_name} AS SELECT * FROM clean_df")

        row_count = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
        print(f"  -> Loaded {row_count} rows | Columns: {list(clean_df.columns)}")
        print(clean_df.tail(3).to_string(index=False))
        print("-" * 60)

    con.close()
    print(f"\n[DONE] Clean DuckDB database saved to {DB_PATH}")

if __name__ == "__main__":
    build_duckdb()
