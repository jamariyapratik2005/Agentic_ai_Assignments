import csv
import json
import os
import time
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from google import genai
from google.genai import types

from coaching_tools import (
    generate_coaching_data,
    get_batch_student_ids,
    read_marks_csv,
    query_fees_db,
    get_rain_forecast,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHAIN_OUTPUTS_JSON = os.path.join(BASE_DIR, "chain_outputs.json")
TRACE_CSV = os.path.join(BASE_DIR, "trace_table.csv")
MEMORY_JSON = os.path.join(BASE_DIR, "agent_memory.json")
FLOW_PNG = os.path.join(BASE_DIR, "agent_flow.png")

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")


def get_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable not set. "
            "Run: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
        )
    return genai.Client(api_key=api_key)


def call_llm(client, prompt: str, json_mode: bool = False) -> str:
    config_kwargs = {"temperature": 0}
    if json_mode:
        config_kwargs["response_mime_type"] = "application/json"
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(**config_kwargs),
    )
    time.sleep(3)
    return response.text.strip()


def execute_plan(plan: dict) -> dict:
    """Execute tool calls described in Prompt 1's JSON plan."""
    batch = plan.get("batch", "A")
    city = plan.get("city", "Ahmedabad")
    student_ids = get_batch_student_ids(batch)

    marks_results = [read_marks_csv(sid) for sid in student_ids]
    fees_results = [query_fees_db(sid) for sid in student_ids]
    weather_result = get_rain_forecast(city)

    return {
        "batch": batch,
        "city": city,
        "student_count": len(student_ids),
        "marks": marks_results,
        "fees": fees_results,
        "weather": weather_result,
    }


def append_memory(entry: dict) -> None:
    history = []
    if os.path.exists(MEMORY_JSON):
        with open(MEMORY_JSON, "r", encoding="utf-8") as f:
            try:
                history = json.load(f)
            except json.JSONDecodeError:
                history = []
    history.append(entry)
    with open(MEMORY_JSON, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def run_chain(client, user_request: str) -> tuple[dict, list[dict]]:
    """Run the 3-prompt chain and return (chain_output_dict, trace_rows)."""
    # Prompt 1: Decompose request into a JSON plan of tool calls
    p1 = f"""You are a coaching institute coordinator agent.
Decompose the user request into a JSON plan of tool calls.
Available tools:
1. read_marks_csv(student_id)
2. query_fees_db(student_id)
3. get_rain_forecast(city)

User request: "{user_request}"

Return ONLY valid JSON with keys:
- "batch": "A" or "B" (default "A")
- "city": city name for weather check (default "Ahmedabad")
- "tool_calls": list of tool names to call in order
- "reasoning": one short sentence explaining the plan
"""
    p1_raw = call_llm(client, p1, json_mode=True)
    try:
        p1_json = json.loads(p1_raw)
    except json.JSONDecodeError:
        p1_json = {
            "batch": "A",
            "city": "Ahmedabad",
            "tool_calls": ["read_marks_csv", "query_fees_db", "get_rain_forecast"],
            "reasoning": "Fetch marks, fees, and rain forecast for the requested batch.",
        }

    # Execute tools from plan
    tool_results = execute_plan(p1_json)

    # Compact combined records for Prompt 2
    combined = []
    fees_map = {f["student_id"]: f for f in tool_results["fees"]}
    for m in tool_results["marks"]:
        sid = m["student_id"]
        f_info = fees_map.get(sid, {})
        combined.append({
            "student_id": sid,
            "name": m["name"],
            "average": m["average"],
            "fee_status": f_info.get("fee_status", "unknown"),
            "amount_due": f_info.get("amount_due", 0),
        })

    # Prompt 2: Filter students with average marks < 40 OR fees overdue
    p2 = f"""You are a coaching data analyst.
From the following student records for Batch {tool_results['batch']}, identify ALL students who have:
- average marks strictly below 40, OR
- fee_status equal to "overdue".

Records:
{json.dumps(combined)}

Return ONLY valid JSON with keys:
- "flagged_students": list of objects with student_id, name, average, fee_status, amount_due, reason
- "total_flagged": integer count
"""
    p2_raw = call_llm(client, p2, json_mode=True)
    try:
        p2_json = json.loads(p2_raw)
    except json.JSONDecodeError:
        flagged = [
            s for s in combined if s["average"] < 40 or s["fee_status"] == "overdue"
        ]
        p2_json = {"flagged_students": flagged, "total_flagged": len(flagged)}

    # Prompt 3: Write a 5-line summary
    p3 = f"""You are a coaching center assistant.
Write a crisp 5-line summary (exactly 5 lines) for the request: "{user_request}".
Include:
- Batch checked and total students flagged for parent calls
- How many have low marks (<40) vs overdue fees
- A few sample student IDs to call first
- Rain forecast note for {tool_results['city']}: {json.dumps(tool_results['weather'])}
- Next step for Friday parent calls.

Flagged data:
{json.dumps(p2_json)}
"""
    p3_text = call_llm(client, p3, json_mode=False)

    mem_entry = {
        "user_input": user_request,
        "batch": tool_results["batch"],
        "total_flagged": p2_json.get("total_flagged", 0),
        "summary_first_line": p3_text.splitlines()[0] if p3_text else "",
    }
    append_memory(mem_entry)

    chain_output = {
        "user_input": user_request,
        "prompt_1_plan": p1_json,
        "prompt_2_filtered": p2_json,
        "prompt_3_summary": p3_text,
    }

    trace_rows = [
        {
            "user_input": user_request,
            "agent": "PlannerAgent (Prompt 1)",
            "reasoning": p1_json.get("reasoning", "Decompose request into tool calls"),
            "tool_call": ", ".join(p1_json.get("tool_calls", [])),
            "result": f"Fetched {tool_results['student_count']} students + weather for {tool_results['city']}",
            "feedback": "Plan executed successfully",
            "memory_update": "Pending final summary",
        },
        {
            "user_input": user_request,
            "agent": "FilterAgent (Prompt 2)",
            "reasoning": "Filter students with average < 40 or fees overdue",
            "tool_call": "read_marks_csv + query_fees_db",
            "result": f"Flagged {p2_json.get('total_flagged', 0)} students",
            "feedback": "Criteria applied at temperature=0",
            "memory_update": "Pending final summary",
        },
        {
            "user_input": user_request,
            "agent": "SummaryAgent (Prompt 3)",
            "reasoning": "Generate 5-line parent-call summary including weather",
            "tool_call": "get_rain_forecast",
            "result": p3_text.replace("\n", " | "),
            "feedback": "5-line summary generated",
            "memory_update": f"Appended run for Batch {tool_results['batch']} to agent_memory.json",
        },
    ]

    return chain_output, trace_rows


def draw_agent_flow(first_run_traces: list[dict], out_path: str = FLOW_PNG) -> None:
    """Draw the first run as a Matplotlib flow diagram of boxes in trace column order."""
    stage_labels = [
        ("user_input", first_run_traces[0]["user_input"]),
        ("agent", " -> ".join(r["agent"] for r in first_run_traces)),
        ("reasoning", first_run_traces[0]["reasoning"]),
        ("tool_call", first_run_traces[0]["tool_call"]),
        ("result", first_run_traces[1]["result"]),
        ("feedback", first_run_traces[2]["feedback"]),
        ("memory_update", first_run_traces[2]["memory_update"]),
    ]

    fig, ax = plt.subplots(figsize=(10, 9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, len(stage_labels) * 1.6 + 1)
    ax.axis("off")
    ax.set_title("Agent Chain Flow Diagram (Run 1)", fontsize=14, fontweight="bold", pad=12)

    colors = ["#E3F2FD", "#E8F5E9", "#FFF3E0", "#F3E5F5", "#E0F7FA", "#FCE4EC", "#EDE7F6"]

    y_positions = [len(stage_labels) * 1.6 - i * 1.6 for i in range(len(stage_labels))]

    for i, ((key, val), y) in enumerate(zip(stage_labels, y_positions)):
        short_val = val if len(val) <= 75 else val[:72] + "..."
        box = mpatches.FancyBboxPatch(
            (1.0, y - 0.45),
            8.0,
            0.95,
            boxstyle="round,pad=0.15",
            facecolor=colors[i % len(colors)],
            edgecolor="#37474F",
            linewidth=1.5,
        )
        ax.add_patch(box)
        ax.text(
            5.0,
            y + 0.12,
            key.upper(),
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="#1A237E",
        )
        ax.text(
            5.0,
            y - 0.18,
            short_val,
            ha="center",
            va="center",
            fontsize=9,
            color="#263238",
        )

        if i < len(stage_labels) - 1:
            ax.annotate(
                "",
                xy=(5.0, y_positions[i + 1] + 0.55),
                xytext=(5.0, y - 0.50),
                arrowprops=dict(arrowstyle="->", lw=1.8, color="#455A64"),
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    generate_coaching_data()
    client = get_client()

    # Clear old memory file for a clean 3-run trace
    if os.path.exists(MEMORY_JSON):
        os.remove(MEMORY_JSON)

    requests_list = [
        "Prepare a Friday parent-call list for batch A",
        "Prepare a Saturday parent-call list for batch B in Mumbai",
        "Check low scorers and fee defaulters for batch A in Delhi",
    ]

    all_chain_outputs = []
    all_trace_rows = []
    first_run_traces = None

    for idx, req in enumerate(requests_list, start=1):
        print(f"\nRunning Chain {idx}/3: {req}")
        chain_out, traces = run_chain(client, req)
        all_chain_outputs.append(chain_out)
        all_trace_rows.extend(traces)
        if idx == 1:
            first_run_traces = traces

    # Save chain_outputs.json
    with open(CHAIN_OUTPUTS_JSON, "w", encoding="utf-8") as f:
        json.dump(all_chain_outputs, f, indent=2)

    # Save trace_table.csv
    fieldnames = [
        "user_input",
        "agent",
        "reasoning",
        "tool_call",
        "result",
        "feedback",
        "memory_update",
    ]
    with open(TRACE_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_trace_rows)

    # Draw Matplotlib flow diagram for Run 1
    if first_run_traces:
        draw_agent_flow(first_run_traces, FLOW_PNG)

    print(f"\nDone! Saved:")
    print(f" - {CHAIN_OUTPUTS_JSON}")
    print(f" - {TRACE_CSV}")
    print(f" - {MEMORY_JSON}")
    print(f" - {FLOW_PNG}")


if __name__ == "__main__":
    main()
