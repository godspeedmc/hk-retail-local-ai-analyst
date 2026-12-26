import pandas as pd
import plotly.express as px
import streamlit as st
from agent import DB_PATH, MODEL_NAME, ask_analyst, get_database_context

# 1. Page Configuration
st.set_page_config(
    page_title="HK Retail Local AI Analyst",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Hong Kong Retail Sales AI Analyst")
st.caption(f"Powered locally by **{MODEL_NAME}** via Ollama + **DuckDB** (`{DB_PATH}`)")


# 2. Helper: Deterministic Plotly Renderer
def render_chart(df: pd.DataFrame, chart_type: str, x_col: str | None, y_col: str | None):
    """Safely renders a Plotly chart from the LLM's chart plan with automatic fallbacks."""
    if df.empty or chart_type == "table" or len(df.columns) < 2:
        return

    # Fallback if Qwen3.5:2B picks a column name that doesn't exactly match the result DataFrame
    cols = list(df.columns)
    x = x_col if x_col in cols else cols[0]
    y = y_col if y_col in cols else cols[1]

    # Ensure Y-axis is numeric before plotting
    if not pd.api.types.is_numeric_dtype(df[y]):
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        if not numeric_cols:
            return
        y = numeric_cols[0]

    if chart_type == "line":
        fig = px.line(
            df,
            x=x,
            y=y,
            markers=True,
            title=f"{y.replace('_', ' ').title()} over {x.replace('_', ' ').title()}",
        )
    elif chart_type == "bar":
        fig = px.bar(
            df,
            x=x,
            y=y,
            title=f"{y.replace('_', ' ').title()} by {x.replace('_', ' ').title()}",
        )
    else:
        return

    fig.update_layout(
        template="plotly_white",
        xaxis_title=x.replace("_", " ").title(),
        yaxis_title=y.replace("_", " ").title(),
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)


# 3. Sidebar: Database Schema & Sample Prompts
with st.sidebar:
    st.header("💡 Sample Questions")
    sample_questions = [
        "What was the monthly total retail sales trend in 2025?",
        "Compare retail sales across different outlet types in 2025.",
        "How did online retail sales perform in Q3 2025?",
        "Which month had the highest retail sales in 2024?",
    ]
    for q in sample_questions:
        if st.button(q, use_container_width=True):
            st.session_state["prefill_question"] = q

    st.divider()
    with st.expander("🗄️ View DuckDB Schema"):
        try:
            st.code(get_database_context(DB_PATH), language="text")
        except Exception as e:
            st.error(f"Could not load DB schema: {e}")


# 4. Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render previous chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "result" in msg:
            res = msg["result"]
            render_chart(res["data"], res["chart_type"], res["x_col"], res["y_col"])
            with st.expander(f"🔍 View SQL & Data (Attempts: {res['attempts']})"):
                st.code(res["sql"], language="sql")
                st.dataframe(res["data"], use_container_width=True)


# 5. Handle User Input (from Chat Box or Sidebar Button)
prompt = st.chat_input("Ask a question about Hong Kong retail sales...")
if "prefill_question" in st.session_state:
    prompt = st.session_state.pop("prefill_question")

if prompt:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Run AI Analyst Agent
    with st.chat_message("assistant"):
        with st.spinner("Thinking & querying DuckDB..."):
            output = ask_analyst(prompt)

        if "error" in output:
            err_msg = f"⚠️ **Query Failed:** {output['error']}\n\n```sql\n{output.get('sql', '')}\n```"
            st.error(err_msg)
            st.session_state.messages.append({"role": "assistant", "content": err_msg})
        else:
            st.markdown(output["summary"])
            render_chart(output["data"], output["chart_type"], output["x_col"], output["y_col"])

            with st.expander(f"🔍 View SQL & Data (Attempts: {output['attempts']})"):
                st.caption(f"**Agent Thought:** {output['thought']}")
                st.code(output["sql"], language="sql")
                st.dataframe(output["data"], use_container_width=True)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": output["summary"],
                    "result": output,
                }
            )
