import csv
import json
import os
import time
from google import genai
from google.genai import types

from complaint_agent import perceive, act, run_rule_agent

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV = os.path.join(BASE_DIR, "society_complaints.csv")
LLM_TICKETS_CSV = os.path.join(BASE_DIR, "tickets_llm.csv")
LLM_OUTPUTS_JSON = os.path.join(BASE_DIR, "llm_think_outputs.json")
COMPARISON_CSV = os.path.join(BASE_DIR, "think_comparison.csv")

ALLOWED_ACTIONS = [
    "call_plumber",
    "call_electrician",
    "notify_secretary",
    "create_ticket",
]

# Read API key strictly from environment variable (never hardcode!)
API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise EnvironmentError(
        "GEMINI_API_KEY environment variable not set. "
        "Set it before running: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
    )

client = genai.Client(api_key=API_KEY)
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")


def think_llm(state: dict) -> tuple[str, str, str]:
    """Use Gemini API at temperature=0 to decide action and reason in JSON format."""
    prompt = f"""You are a housing society complaint desk agent.
Choose the single best action for this complaint from ONLY these 4 options:
- call_plumber (for water leaks, taps, pipes)
- call_electrician (for power cuts, electricity issues, lift/elevator stuck)
- notify_secretary (for parking disputes, noise complaints)
- create_ticket (for garbage, housekeeping, or general issues)

Complaint details:
- Flat: {state["flat_no"]}
- Perceived Category: {state["category"]}
- Urgency: {state["urgency"]}
- Message: {state["raw_message"]}

Return ONLY valid JSON with two keys: "action" and "reason".
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
        ),
    )

    raw_text = response.text.strip()
    try:
        parsed = json.loads(raw_text)
        action = parsed.get("action", "create_ticket")
        if action not in ALLOWED_ACTIONS:
            action = "create_ticket"
        reason = parsed.get("reason", "No reason provided.")
    except json.JSONDecodeError:
        action = "create_ticket"
        reason = "Fallback due to invalid JSON from LLM."

    return action, reason, raw_text


def main():
    # 1. Run rule-based agent first for comparison
    rule_matches, total = run_rule_agent()
    print(f"Rule-based Agent: {rule_matches}/{total} matched.")

    # 2. Run LLM-based agent over the same 40 messages
    if os.path.exists(LLM_TICKETS_CSV):
        os.remove(LLM_TICKETS_CSV)

    llm_matches = 0
    raw_outputs = []

    with open(INPUT_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for idx, row in enumerate(rows, start=1):
        state = perceive(row["message"])
        action, reason, raw_reply = think_llm(state)
        act(action, state, msg_id=row["msg_id"], reason=reason, tickets_path=LLM_TICKETS_CSV)

        is_match = action == row["expected_action"]
        if is_match:
            llm_matches += 1

        raw_outputs.append({
            "msg_id": row["msg_id"],
            "expected_action": row["expected_action"],
            "llm_action": action,
            "match": is_match,
            "raw_reply": raw_reply,
        })

        print(f"[{idx}/{len(rows)}] {row['msg_id']}: expected={row['expected_action']}, llm={action}")
        # Short pause between calls to respect free-tier rate limits
        time.sleep(4)

    # Save raw LLM replies
    with open(LLM_OUTPUTS_JSON, "w", encoding="utf-8") as f:
        json.dump(raw_outputs, f, indent=2)

    # Save comparison CSV
    with open(COMPARISON_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["version", "matches", "total", "accuracy_pct"])
        writer.writeheader()
        writer.writerow({
            "version": "rule_based_think",
            "matches": rule_matches,
            "total": total,
            "accuracy_pct": round((rule_matches / total) * 100, 2),
        })
        writer.writerow({
            "version": "llm_think_gemini",
            "matches": llm_matches,
            "total": total,
            "accuracy_pct": round((llm_matches / total) * 100, 2),
        })

    print(f"\nLLM Agent: {llm_matches}/{total} matched.")
    print(f"Saved raw outputs to {LLM_OUTPUTS_JSON}")
    print(f"Saved comparison to {COMPARISON_CSV}")


if __name__ == "__main__":
    main()
