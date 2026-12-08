import csv
import os
import re
import time
from google import genai
from google.genai import types

from fest_tools import generate_fest_tickets, seats_left, ticket_price

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROMPT_FILE = os.path.join(BASE_DIR, "react_prompt.txt")
THOUGHTS_LOG = os.path.join(BASE_DIR, "thoughts.log")
ACTIONS_LOG = os.path.join(BASE_DIR, "actions.log")
COMPARISON_CSV = os.path.join(BASE_DIR, "react_vs_direct.csv")

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
MAX_STEPS = 5

TOOLS = {
    "seats_left": seats_left,
    "ticket_price": ticket_price,
}

ACTION_PATTERN = re.compile(r"Action:\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\[([^\]]+)\]")


def get_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable not set. "
            "Run: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
        )
    return genai.Client(api_key=api_key)


def load_prompt_template() -> str:
    with open(PROMPT_FILE, "r", encoding="utf-8") as f:
        return f.read()


def run_react_agent(client, question: str) -> tuple[str, int]:
    """
    Run the ReAct loop (max 5 steps) at temperature=0, stopping before 'Observation:'.
    Logs Thought lines to thoughts.log and Action + Result to actions.log.
    Returns (final_answer, steps_taken).
    """
    prompt = load_prompt_template().format(question=question)
    steps_taken = 0
    final_answer = "Unable to determine answer within max steps."

    with open(THOUGHTS_LOG, "a", encoding="utf-8") as tlog, open(ACTIONS_LOG, "a", encoding="utf-8") as alog:
        tlog.write(f"\n=== Question: {question} ===\n")
        alog.write(f"\n=== Question: {question} ===\n")

        for step in range(1, MAX_STEPS + 1):
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0,
                    stop_sequences=["Observation:"],
                ),
            )
            time.sleep(2)
            chunk = (response.text or "").strip()

            # Log all Thought lines
            for line in chunk.splitlines():
                if line.strip().startswith("Thought:"):
                    tlog.write(f"[Step {step}] {line.strip()}\n")

            # Check for Final Answer
            fa_match = re.search(r"Final Answer:\s*(.+)", chunk, re.IGNORECASE | re.DOTALL)
            if fa_match:
                final_answer = fa_match.group(1).strip().splitlines()[0].strip()
                break

            # Parse Action: tool_name[arg1, arg2]
            act_match = ACTION_PATTERN.search(chunk)
            if not act_match:
                alog.write(f"[Step {step}] No valid Action parsed from: {chunk}\n")
                break

            tool_name = act_match.group(1).strip()
            raw_args = [a.strip().strip("'\"") for a in act_match.group(2).split(",")]
            steps_taken += 1

            if tool_name in TOOLS and len(raw_args) == 2:
                try:
                    obs = TOOLS[tool_name](raw_args[0], raw_args[1])
                except Exception as exc:
                    obs = f"ERROR: {exc}"
            else:
                obs = f"ERROR: Unknown tool or invalid args: {tool_name}{raw_args}"

            alog.write(f"[Step {step}] Action: {tool_name}[{', '.join(raw_args)}] -> Observation: {obs}\n")

            # Append chunk + Observation to prompt for next step
            prompt += f"{chunk}\nObservation: {obs}\n"

    return final_answer, steps_taken


def run_direct_llm(client, question: str) -> str:
    """Ask the same LLM directly with NO tools at temperature=0."""
    prompt = (
        "Answer this question about TechNova College Fest 2026 tickets concisely in one line "
        "with exact numbers (if you don't know, give your best guess):\n"
        f"{question}"
    )
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0),
    )
    time.sleep(2)
    return (response.text or "").strip().splitlines()[0].strip()


def build_test_cases() -> list[dict]:
    """Build 6 questions with ground-truth answers computed directly from fest_tickets.csv."""
    # Q1: Cost of 2 Alumni tickets on day 2 and seats then left
    q1_cost = 2 * ticket_price(2, "Alumni")
    q1_left = seats_left(2, "Alumni") - 2

    # Q2: Cost of 4 Student tickets on day 1
    q2_cost = 4 * ticket_price(1, "Student")

    # Q3: Seats left for Guest on day 3
    q3_left = seats_left(3, "Guest")

    # Q4: Total cost of 1 Student + 1 Guest ticket on day 3
    q4_cost = ticket_price(3, "Student") + ticket_price(3, "Guest")

    # Q5: Cost of 3 Guest tickets on day 1 and seats then left
    q5_cost = 3 * ticket_price(1, "Guest")
    q5_left = seats_left(1, "Guest") - 3

    # Q6: Combined seats left for Alumni on day 1 and day 3
    q6_left = seats_left(1, "Alumni") + seats_left(3, "Alumni")

    return [
        {
            "question": "What is the cost of 2 Alumni tickets on day 2 and how many seats are left after buying them?",
            "true_answer": f"Rs {q1_cost}, {q1_left} seats left",
            "expected_nums": [str(q1_cost), str(q1_left)],
        },
        {
            "question": "What is the total cost of 4 Student tickets on day 1?",
            "true_answer": f"Rs {q2_cost}",
            "expected_nums": [str(q2_cost)],
        },
        {
            "question": "How many Guest seats are currently left on day 3?",
            "true_answer": f"{q3_left} seats",
            "expected_nums": [str(q3_left)],
        },
        {
            "question": "What is the combined cost of 1 Student ticket and 1 Guest ticket on day 3?",
            "true_answer": f"Rs {q4_cost}",
            "expected_nums": [str(q4_cost)],
        },
        {
            "question": "What is the cost of 3 Guest tickets on day 1 and how many Guest seats remain after buying them?",
            "true_answer": f"Rs {q5_cost}, {q5_left} seats left",
            "expected_nums": [str(q5_cost), str(q5_left)],
        },
        {
            "question": "How many total Alumni seats are left across day 1 and day 3 combined?",
            "true_answer": f"{q6_left} seats",
            "expected_nums": [str(q6_left)],
        },
    ]


def is_correct(answer_text: str, expected_nums: list[str]) -> bool:
    """Check if all ground-truth numbers appear in the model's answer."""
    return all(num in answer_text for num in expected_nums)


def main():
    generate_fest_tickets()
    client = get_client()

    # Clear old logs
    for log_path in [THOUGHTS_LOG, ACTIONS_LOG]:
        if os.path.exists(log_path):
            os.remove(log_path)

    cases = build_test_cases()
    rows = []
    react_correct = 0
    direct_correct = 0

    for idx, case in enumerate(cases, start=1):
        q = case["question"]
        print(f"\n[{idx}/6] {q}")

        react_ans, steps = run_react_agent(client, q)
        direct_ans = run_direct_llm(client, q)

        if is_correct(react_ans, case["expected_nums"]):
            react_correct += 1
        if is_correct(direct_ans, case["expected_nums"]):
            direct_correct += 1

        print(f"  True:   {case['true_answer']}")
        print(f"  ReAct:  {react_ans} (steps={steps})")
        print(f"  Direct: {direct_ans}")

        rows.append({
            "question": q,
            "true_answer": case["true_answer"],
            "react_answer": react_ans,
            "direct_answer": direct_ans,
            "react_steps": steps,
        })

    with open(COMPARISON_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["question", "true_answer", "react_answer", "direct_answer", "react_steps"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n=== Accuracy Summary ===")
    print(f"ReAct Agent Correct: {react_correct}/{len(cases)}")
    print(f"Direct LLM Correct:  {direct_correct}/{len(cases)}")
    print(f"Saved comparison to {COMPARISON_CSV}")
    print(f"Saved logs to {THOUGHTS_LOG} and {ACTIONS_LOG}")


if __name__ == "__main__":
    main()
