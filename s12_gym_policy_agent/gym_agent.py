import csv
import json
import os
import time
from google import genai
from google.genai import types

from gym_tools import search_policy, fee_calculator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TOOL_RUNS_JSON = os.path.join(BASE_DIR, "gym_tool_runs.json")
EVAL_CSV = os.path.join(BASE_DIR, "gym_agent_eval.csv")

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

TOOL_FUNCTIONS = {
    "search_policy": search_policy,
    "fee_calculator": fee_calculator,
}

SEARCH_POLICY_DECL = types.FunctionDeclaration(
    name="search_policy",
    description=(
        "Search the IronPulse Fitness Club policy PDF for rules on membership base fees, "
        "discounts, GST rate, freeze rules, cancellation/refunds, guest passes, and club hours."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "question": types.Schema(
                type=types.Type.STRING,
                description="Natural language question to search in the gym policy PDF.",
            )
        },
        required=["question"],
    ),
)

FEE_CALC_DECL = types.FunctionDeclaration(
    name="fee_calculator",
    description=(
        "Calculate the exact final membership fee in INR for 1, 3, 6, or 12 months "
        "after applying discount_pct and gst_pct."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "plan_months": types.Schema(
                type=types.Type.INTEGER,
                description="Plan duration in months: must be 1, 3, 6, or 12.",
            ),
            "discount_pct": types.Schema(
                type=types.Type.NUMBER,
                description="Discount percentage (e.g., 10 for 10% discount, 0 if none).",
            ),
            "gst_pct": types.Schema(
                type=types.Type.NUMBER,
                description="GST percentage (standard gym GST is 18).",
            ),
        },
        required=["plan_months", "discount_pct", "gst_pct"],
    ),
)


def get_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable not set. "
            "Run: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
        )
    return genai.Client(api_key=api_key)


def _declarations_for_plan(plan_name: str) -> list[types.Tool]:
    if plan_name == "search_policy":
        return [types.Tool(function_declarations=[SEARCH_POLICY_DECL])]
    elif plan_name == "fee_calculator":
        return [types.Tool(function_declarations=[FEE_CALC_DECL])]
    else:
        return [types.Tool(function_declarations=[SEARCH_POLICY_DECL, FEE_CALC_DECL])]


def run_tool_calling_loop(client, question: str, allowed_plan: str = "both") -> dict:
    """
    Simple multi-turn function-calling loop with Gemini at temperature=0.
    Executes tool calls and feeds results back until the model produces a final answer.
    """
    tools = _declarations_for_plan(allowed_plan)
    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=question)],
        )
    ]
    tool_calls_made = []
    final_answer = ""

    for _ in range(5):
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=0,
                tools=tools,
                system_instruction=(
                    "You are the IronPulse Fitness Club assistant. Always use the provided tools "
                    "to check policy rules or calculate exact INR fees before answering concisely."
                ),
            ),
        )
        time.sleep(2.5)

        if response.function_calls:
            # Append model's function call turn
            if response.candidates and response.candidates[0].content:
                contents.append(response.candidates[0].content)

            response_parts = []
            for fc in response.function_calls:
                fname = fc.name
                fargs = dict(fc.args) if fc.args else {}
                if fname in TOOL_FUNCTIONS:
                    try:
                        fresult = TOOL_FUNCTIONS[fname](**fargs)
                    except Exception as exc:
                        fresult = {"error": str(exc)}
                else:
                    fresult = {"error": f"Unknown tool: {fname}"}

                tool_calls_made.append({
                    "tool": fname,
                    "args": fargs,
                    "result": fresult,
                })
                response_parts.append(
                    types.Part.from_function_response(
                        name=fname,
                        response={"result": fresult},
                    )
                )

            contents.append(types.Content(role="user", parts=response_parts))
        else:
            final_answer = (response.text or "").strip()
            break

    return {
        "question": question,
        "tool_calls": tool_calls_made,
        "final_answer": final_answer,
    }


def plan_question(client, question: str) -> dict:
    """
    Task 3 planning step: before any tool runs, output a JSON plan saying whether to use
    'search_policy', 'fee_calculator', or 'both'.
    """
    prompt = f"""You are a planner for the IronPulse Fitness Club agent.
Decide which tool(s) are needed to answer the member's question:
- "search_policy": ONLY policy/rule lookup is needed (freeze rules, cancellation, guest passes, hours, etc.) and NO fee math is needed.
- "fee_calculator": ONLY exact fee calculation is needed because the user already gave plan_months, discount_pct, and gst_pct.
- "both": BOTH policy lookup (e.g., to check eligible discount, GST rate, or rules) AND fee calculation are needed.

Member question: "{question}"

Return ONLY valid JSON with keys:
- "plan": one of "search_policy", "fee_calculator", or "both"
- "reason": one short sentence explaining the choice
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
        ),
    )
    time.sleep(2.5)
    try:
        parsed = json.loads((response.text or "").strip())
        plan = str(parsed.get("plan", "both")).strip().lower()
        if plan not in {"search_policy", "fee_calculator", "both"}:
            plan = "both"
        return {"plan": plan, "reason": parsed.get("reason", "")}
    except json.JSONDecodeError:
        return {"plan": "both", "reason": "Fallback plan due to JSON parse error."}


def run_task2(client) -> None:
    """Task 2: Run 6 member questions through the tool-calling loop and save gym_tool_runs.json."""
    questions = [
        "Can I freeze a 1-month membership?",
        "How many complimentary guest passes come with a 6-month plan?",
        "What is the total fee for a 3-month plan with 10% discount and 18% GST?",
        "Calculate the total fee for a 12-month plan with 15% discount and 18% GST.",
        "If I cancel my membership within 5 days of joining, how much refund will I get?",
        "What is the student discount on a 6-month plan and what will the final fee be with GST?",
    ]

    runs = []
    print("=== Task 2: Running 6 member questions ===")
    for idx, q in enumerate(questions, start=1):
        res = run_tool_calling_loop(client, q, allowed_plan="both")
        runs.append(res)
        used = [tc["tool"] for tc in res["tool_calls"]]
        print(f"[{idx}/6] Tools={used} | Answer={res['final_answer'][:100]}")

    with open(TOOL_RUNS_JSON, "w", encoding="utf-8") as f:
        json.dump(runs, f, indent=2)
    print(f"Saved 6 tool runs to {TOOL_RUNS_JSON}\n")


def run_task3(client) -> None:
    """
    Task 3: Run 8 questions (3 policy-only, 2 calculation-only, 3 needing both)
    through planner -> executor and save gym_agent_eval.csv.
    """
    eval_cases = [
        # 3 policy-only
        ("What are the freeze duration limits for a 12-month membership?", "search_policy"),
        ("How much does an extra guest day pass cost and what ID is required?", "search_policy"),
        ("What is the cancellation policy after 7 days of joining?", "search_policy"),
        # 2 calculation-only
        ("Calculate the total fee for a 6-month plan with 0% discount and 18% GST.", "fee_calculator"),
        ("What is the total payable amount for a 12-month plan with 20% discount and 18% GST?", "fee_calculator"),
        # 3 needing both
        ("Check the student discount rule for a 3-month plan and calculate my final fee with GST.", "both"),
        ("Can a student get a discount on a 1-month plan, and what is the total fee with GST?", "both"),
        ("Check the standard GST rate and corporate discount for a 12-month plan, then calculate the final total.", "both"),
    ]

    rows = []
    correct_count = 0
    print("=== Task 3: Running 8 planned evaluation questions ===")
    for idx, (q, expected_plan) in enumerate(eval_cases, start=1):
        plan_obj = plan_question(client, q)
        actual_plan = plan_obj["plan"]
        is_correct = actual_plan == expected_plan
        if is_correct:
            correct_count += 1

        exec_res = run_tool_calling_loop(client, q, allowed_plan=actual_plan)
        rows.append({
            "question": q,
            "expected_plan": expected_plan,
            "actual_plan": actual_plan,
            "plan_correct": is_correct,
            "answer": exec_res["final_answer"].replace("\n", " "),
        })
        print(f"[{idx}/8] expected={expected_plan:14s} | actual={actual_plan:14s} | ok={is_correct}")

    with open(EVAL_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["question", "expected_plan", "actual_plan", "plan_correct", "answer"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nPlanner Accuracy: {correct_count}/{len(eval_cases)}")
    print(f"Saved evaluation results to {EVAL_CSV}")


def main():
    client = get_client()
    run_task2(client)
    run_task3(client)


if __name__ == "__main__":
    main()
