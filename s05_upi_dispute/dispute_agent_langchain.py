import csv
import os
import time
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

try:
    # LangChain v1+
    from langchain.agents import create_agent as build_agent
    AGENT_API = "langchain_v1"
except ImportError:
    # LangChain v0.3 + LangGraph
    from langgraph.prebuilt import create_react_agent as build_agent
    AGENT_API = "langgraph_prebuilt"

from dispute_tools import find_last_failed, get_refund_status, calc_refund_amount
from dispute_agent import run_scripted_agent

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
COMPARISON_CSV = os.path.join(BASE_DIR, "workflow_comparison.csv")
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")


@tool
def tool_find_last_failed(payer_id: str) -> dict:
    """Find the most recent FAILED UPI transaction for a given payer_id (e.g., P0007)."""
    return find_last_failed(payer_id)


@tool
def tool_get_refund_status(txn_id: str) -> dict:
    """Get the refund status for a given UPI transaction ID (e.g., TXN00215)."""
    return get_refund_status(txn_id)


@tool
def tool_calc_refund_amount(txn_id: str) -> dict:
    """Calculate the eligible refund amount in INR for a given UPI transaction ID."""
    return calc_refund_amount(txn_id)


def create_langchain_dispute_agent():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable not set. "
            "Run: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
        )

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=api_key,
        temperature=0,
    )
    tools = [tool_find_last_failed, tool_get_refund_status, tool_calc_refund_amount]

    if AGENT_API == "langchain_v1":
        return build_agent(
            model=llm,
            tools=tools,
            system_prompt=(
                "You are a UPI dispute assistant. Always use the provided tools to find the "
                "last failed payment, check its refund status, and calculate the refund amount "
                "before giving a concise final answer."
            ),
        )
    else:
        return build_agent(llm, tools)


def run_langchain_agent(agent, question: str) -> dict:
    t0 = time.perf_counter()
    result = agent.invoke({"messages": [("user", question)]})
    elapsed = round(time.perf_counter() - t0, 3)

    messages = result.get("messages", [])
    tool_calls_count = 0
    llm_calls_count = 0

    for m in messages:
        m_type = getattr(m, "type", "")
        if m_type == "ai":
            llm_calls_count += 1
        elif m_type == "tool":
            tool_calls_count += 1

    last_content = messages[-1].content if messages else ""
    if isinstance(last_content, list):
        final_answer = " ".join(
            part.get("text", str(part)) if isinstance(part, dict) else str(part)
            for part in last_content
        ).strip()
    else:
        final_answer = str(last_content).strip()

    return {
        "steps_taken": tool_calls_count,
        "llm_calls": llm_calls_count,
        "seconds": elapsed,
        "final_answer": final_answer.replace("\n", " "),
    }


def main():
    questions = [
        "Where is the refund of payer P0007's last failed payment?",
        "What is the refund status and refund amount of payer P0012's last failed payment?",
    ]

    lc_agent = create_langchain_dispute_agent()
    rows = []

    for q in questions:
        # 1. Scripted State Machine Agent
        t0 = time.perf_counter()
        sm_res = run_scripted_agent(q, trace_path=None)
        sm_sec = round(time.perf_counter() - t0, 5)
        rows.append({
            "version": "scripted_state_machine",
            "question": q,
            "steps_taken": sm_res["steps_taken"],
            "llm_calls": sm_res["llm_calls"],
            "seconds": sm_sec,
            "final_answer": sm_res["final_answer"],
        })

        # 2. LangChain Agent (Gemini, temperature=0)
        lc_res = run_langchain_agent(lc_agent, q)
        rows.append({
            "version": "langchain_gemini",
            "question": q,
            "steps_taken": lc_res["steps_taken"],
            "llm_calls": lc_res["llm_calls"],
            "seconds": lc_res["seconds"],
            "final_answer": lc_res["final_answer"],
        })
        print(f"Done comparing: {q}")
        time.sleep(3)

    with open(COMPARISON_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["version", "question", "steps_taken", "llm_calls", "seconds", "final_answer"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved comparison to {COMPARISON_CSV}")


if __name__ == "__main__":
    main()
