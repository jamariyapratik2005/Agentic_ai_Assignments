import json
import os
import time
from langchain_google_genai import ChatGoogleGenerativeAI

try:
    # LangChain v1+
    from langchain.agents import create_agent as build_agent
    AGENT_API = "langchain_v1"
except ImportError:
    # LangChain v0.3 + LangGraph
    from langgraph.prebuilt import create_react_agent as build_agent
    AGENT_API = "langgraph_prebuilt"

from bike_tools import generate_bike_listings, search_listings, average_price

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RUNS_JSON = os.path.join(BASE_DIR, "bike_agent_runs.json")
TRANSCRIPT_MD = os.path.join(BASE_DIR, "bike_chat_transcript.md")
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")


def create_bike_agent():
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
    tools = [search_listings, average_price]
    system_prompt = (
        "You are a helpful used two-wheeler assistant for Gujarat cities "
        "(Ahmedabad, Surat, Vadodara, Rajkot). Always use the provided tools "
        "to look up listings or average brand prices before answering concisely."
    )

    if AGENT_API == "langchain_v1":
        return build_agent(model=llm, tools=tools, system_prompt=system_prompt)
    else:
        return build_agent(llm, tools, prompt=system_prompt)


def _extract_text(content) -> str:
    if isinstance(content, list):
        return " ".join(
            part.get("text", str(part)) if isinstance(part, dict) else str(part)
            for part in content
        ).strip()
    return str(content).strip()


def _extract_tool_calls(messages: list, start_index: int = 0) -> list[dict]:
    """Extract tool calls and their outputs from the slice of new messages."""
    calls = []
    for m in messages[start_index:]:
        m_type = getattr(m, "type", "")
        if m_type == "ai" and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                calls.append({
                    "tool": tc.get("name"),
                    "args": tc.get("args"),
                })
        elif m_type == "tool":
            calls.append({
                "tool_output_from": getattr(m, "name", "tool"),
                "output": _extract_text(m.content),
            })
    return calls


def run_task2_four_questions(agent) -> None:
    """Task 2: Ask 4 independent questions and save answers + tool calls to bike_agent_runs.json."""
    questions = [
        "What is the cheapest two-wheeler listing in Surat under Rs 60,000?",
        "What is the average price of Veloza bikes?",
        "Find the top 2 cheapest listings in Ahmedabad under Rs 50,000.",
        "Compare the average price of Kinetix and Rydor two-wheelers.",
    ]

    runs = []
    for idx, q in enumerate(questions, start=1):
        print(f"\n[Task 2 - Q{idx}/4] {q}")
        result = agent.invoke({"messages": [("user", q)]})
        messages = result.get("messages", [])
        answer = _extract_text(messages[-1].content) if messages else ""
        tool_calls = _extract_tool_calls(messages, start_index=0)

        runs.append({
            "question": q,
            "tool_calls": tool_calls,
            "answer": answer,
        })
        print(f"  Answer: {answer}")
        time.sleep(3)

    with open(RUNS_JSON, "w", encoding="utf-8") as f:
        json.dump(runs, f, indent=2)
    print(f"\nSaved 4 runs to {RUNS_JSON}")


def run_task3_vadodara_chat(agent) -> None:
    """
    Task 3: Run a scripted 3-turn chat on Vadodara listings with conversation memory
    (passing the stored message list on each call) and save bike_chat_transcript.md.
    """
    turns = [
        "Show me the 2 cheapest two-wheeler listings in Vadodara under Rs 55,000.",
        "Show only the cheaper one.",
        "What is the average price of that bike's brand across all cities?",
    ]

    # Conversation memory: stored message list passed on every call
    history = []
    md_lines = [
        "# Vadodara Two-Wheeler Chat Transcript (3-Turn Memory Demo)",
        "",
        "Conversation memory is maintained by passing the accumulated message list on every turn.",
        "",
    ]

    for idx, user_msg in enumerate(turns, start=1):
        print(f"\n[Task 3 - Turn {idx}/3] User: {user_msg}")
        prev_len = len(history)
        history.append(("user", user_msg))

        result = agent.invoke({"messages": history})
        history = result.get("messages", history)

        new_tool_calls = _extract_tool_calls(history, start_index=prev_len)
        answer = _extract_text(history[-1].content) if history else ""

        print(f"  Agent: {answer}")

        md_lines.append(f"## Turn {idx}")
        md_lines.append(f"**User:** {user_msg}")
        md_lines.append("")
        md_lines.append("**Tool Calls:**")
        if new_tool_calls:
            md_lines.append("```json")
            md_lines.append(json.dumps(new_tool_calls, indent=2))
            md_lines.append("```")
        else:
            md_lines.append("_No tool calls needed (answered from conversation memory)._")
        md_lines.append("")
        md_lines.append(f"**Assistant:** {answer}")
        md_lines.append("")
        time.sleep(3)

    with open(TRANSCRIPT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print(f"\nSaved 3-turn transcript to {TRANSCRIPT_MD}")


def main():
    generate_bike_listings(300)
    agent = create_bike_agent()
    run_task2_four_questions(agent)
    run_task3_vadodara_chat(agent)


if __name__ == "__main__":
    main()
