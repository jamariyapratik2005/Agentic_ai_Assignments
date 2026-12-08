import asyncio
import csv
import json
import os
import sys
from typing import Annotated, TypedDict

import pandas as pd
import seaborn as sns
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(BASE_DIR, "flights_server.py")
ANSWERS_JSON = os.path.join(BASE_DIR, "flights_agent_answers.json")
VERIFY_CSV = os.path.join(BASE_DIR, "verify_report.csv")

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

# Reference DataFrame for independent pandas verification in the verify node
FLIGHTS_DF: pd.DataFrame = sns.load_dataset("flights")
MIN_YEAR = int(FLIGHTS_DF["year"].min())
MAX_YEAR = int(FLIGHTS_DF["year"].max())


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    verifications: list[dict]


def get_llm():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable not set. "
            "Run: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
        )
    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=api_key,
        temperature=0,
    )


def _extract_text(content) -> str:
    if isinstance(content, list):
        return " ".join(
            part.get("text", str(part)) if isinstance(part, dict) else str(part)
            for part in content
        ).strip()
    return str(content).strip()


def _normalize_tool_output(raw_text: str) -> str:
    """Convert raw tool JSON output into a clean canonical value string for comparison."""
    try:
        data = json.loads(raw_text)
    except Exception:
        return raw_text.strip()

    if isinstance(data, dict):
        if "error" in data:
            return f"ERROR: {data['error']}"
        if "total_passengers" in data:
            return f"total_passengers={int(data['total_passengers'])}"
        if "busiest_month" in data:
            return f"busiest_month={data['busiest_month']} ({int(data['passengers'])})"
        if "growth_pct" in data:
            return f"growth_pct={round(float(data['growth_pct']), 1)}%"
    return json.dumps(data, sort_keys=True)


def compute_pandas_expected(tool_name: str, args: dict) -> str:
    """Recompute the exact expected tool output directly with pandas."""
    if tool_name == "total_passengers":
        yr = int(args["year"])
        sub = FLIGHTS_DF[FLIGHTS_DF["year"] == yr]
        if sub.empty:
            return f"ERROR: Year {yr} is outside available range ({MIN_YEAR}-{MAX_YEAR})."
        return f"total_passengers={int(sub['passengers'].sum())}"

    elif tool_name == "busiest_month":
        yr = int(args["year"])
        sub = FLIGHTS_DF[FLIGHTS_DF["year"] == yr]
        if sub.empty:
            return f"ERROR: Year {yr} is outside available range ({MIN_YEAR}-{MAX_YEAR})."
        max_idx = sub["passengers"].idxmax()
        m_name = str(sub.loc[max_idx, "month"])
        p_val = int(sub.loc[max_idx, "passengers"])
        return f"busiest_month={m_name} ({p_val})"

    elif tool_name == "growth_pct":
        ya = int(args["year_a"])
        yb = int(args["year_b"])
        sub_a = FLIGHTS_DF[FLIGHTS_DF["year"] == ya]
        sub_b = FLIGHTS_DF[FLIGHTS_DF["year"] == yb]
        if sub_a.empty or sub_b.empty:
            return f"ERROR: One or both years ({ya}, {yb}) are outside available range ({MIN_YEAR}-{MAX_YEAR})."
        tot_a = int(sub_a["passengers"].sum())
        tot_b = int(sub_b["passengers"].sum())
        pct = round(((tot_b - tot_a) / tot_a) * 100.0, 1)
        return f"growth_pct={pct}%"

    return f"ERROR: Unknown tool '{tool_name}'"


def build_flights_graph(llm_with_tools, mcp_tools: list):
    """
    Build LangGraph StateGraph:
      START -> llm -> (conditional: tools_condition) -> tools -> llm
                   -> verify -> END
    """

    async def llm_node(state: AgentState) -> dict:
        response = await llm_with_tools.ainvoke(state["messages"])
        return {"messages": [response]}

    tool_node = ToolNode(mcp_tools)

    def verify_node(state: AgentState) -> dict:
        """
        Recompute every tool call recorded in the graph state directly with pandas
        and flag any mismatch between tool output and pandas value.
        """
        tool_outputs_by_id = {}
        for msg in state["messages"]:
            if isinstance(msg, ToolMessage):
                tool_outputs_by_id[msg.tool_call_id] = _extract_text(msg.content)

        verifications = []
        for msg in state["messages"]:
            if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    tc_id = tc.get("id")
                    t_name = tc.get("name", "")
                    t_args = tc.get("args", {})
                    raw_out = tool_outputs_by_id.get(tc_id, "")

                    tool_val = _normalize_tool_output(raw_out)
                    pandas_val = compute_pandas_expected(t_name, t_args)
                    is_match = (tool_val == pandas_val)

                    if not is_match:
                        print(f"  [MISMATCH FLAGGED] {t_name}({t_args}): tool='{tool_val}' vs pandas='{pandas_val}'")

                    verifications.append({
                        "tool": t_name,
                        "args": t_args,
                        "tool_value": tool_val,
                        "pandas_value": pandas_val,
                        "match": is_match,
                    })

        if not verifications:
            verifications.append({
                "tool": "none",
                "args": {},
                "tool_value": "NO_TOOL_CALLED",
                "pandas_value": "EXPECTED_TOOL_CALL",
                "match": False,
            })

        return {"verifications": verifications}

    graph_builder = StateGraph(AgentState)
    graph_builder.add_node("llm", llm_node)
    graph_builder.add_node("tools", tool_node)
    graph_builder.add_node("verify", verify_node)

    graph_builder.add_edge(START, "llm")
    graph_builder.add_conditional_edges(
        "llm",
        tools_condition,
        {
            "tools": "tools",
            END: "verify",
        },
    )
    graph_builder.add_edge("tools", "llm")
    graph_builder.add_edge("verify", END)

    return graph_builder.compile()


async def run_question(graph, question: str) -> dict:
    sys_prompt = SystemMessage(
        content=(
            "You are an airline passenger statistics assistant. "
            "ALWAYS call the provided MCP tools (`total_passengers`, `busiest_month`, `growth_pct`) "
            "for every year mentioned in the user's question—even if the year might be outside 1949-1960—"
            "so the tool itself validates the year. Answer concisely in 1-2 sentences."
        )
    )
    final_state = await graph.ainvoke({
        "messages": [sys_prompt, ("user", question)],
        "question": question,
        "verifications": [],
    })

    messages = final_state.get("messages", [])
    final_answer = _extract_text(messages[-1].content) if messages else ""
    verifications = final_state.get("verifications", [])

    await asyncio.sleep(2.5)
    return {
        "question": question,
        "answer": final_answer,
        "verifications": verifications,
    }


async def main():
    llm = get_llm()
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[SERVER_SCRIPT],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            mcp_tools = await load_mcp_tools(session)
            llm_with_tools = llm.bind_tools(mcp_tools)
            graph = build_flights_graph(llm_with_tools, mcp_tools)

            # --- Part 2: Run 5 questions and save flights_agent_answers.json ---
            part2_questions = [
                "How many total passengers flew in 1955?",
                "Which month was the busiest in 1960 and how many passengers flew?",
                "What was the percentage passenger growth from 1955 to 1960?",
                "What was the busiest month in 1949?",
                "Compare total passengers in 1950 and 1958, and give the growth percentage between them.",
            ]

            print("=== Part 2: Running 5 questions through LangGraph MCP agent ===")
            part2_results = []
            for idx, q in enumerate(part2_questions, start=1):
                res = await run_question(graph, q)
                part2_results.append(res)
                print(f"[{idx}/5] Q: {q}")
                print(f"      A: {res['answer']}")

            with open(ANSWERS_JSON, "w", encoding="utf-8") as f:
                json.dump(part2_results, f, indent=2)
            print(f"Saved 5 agent answers to {ANSWERS_JSON}\n")

            # --- Part 3: Run 8 questions (including 2 outside 1949-1960) and save verify_report.csv ---
            part3_questions = [
                "What were the total passengers in 1949?",
                "Which month was the busiest in 1952?",
                "What was the passenger growth percentage from 1949 to 1954?",
                "How many total passengers flew in 1957?",
                "Which month had the highest passengers in 1959?",
                "What was the percentage growth in passengers from 1951 to 1960?",
                "How many total passengers flew in 1945?",   # Outside 1949-1960
                "Which month was the busiest in 1965?",    # Outside 1949-1960
            ]

            print("=== Part 3: Running 8 questions with pandas verify node ===")
            csv_rows = []
            all_matched = True

            for idx, q in enumerate(part3_questions, start=1):
                res = await run_question(graph, q)
                verifs = res["verifications"]

                tool_val_str = "; ".join(v["tool_value"] for v in verifs)
                pandas_val_str = "; ".join(v["pandas_value"] for v in verifs)
                row_match = all(v["match"] for v in verifs)
                if not row_match:
                    all_matched = False

                csv_rows.append({
                    "question": q,
                    "tool_value": tool_val_str,
                    "pandas_value": pandas_val_str,
                    "match": row_match,
                })
                print(f"[{idx}/8] match={row_match} | tool='{tool_val_str}' | pandas='{pandas_val_str}'")

            with open(VERIFY_CSV, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=["question", "tool_value", "pandas_value", "match"],
                )
                writer.writeheader()
                writer.writerows(csv_rows)

            print(f"\nSaved verification report to {VERIFY_CSV} (all_matched={all_matched})")


if __name__ == "__main__":
    asyncio.run(main())
