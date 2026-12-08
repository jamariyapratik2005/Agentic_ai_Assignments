import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from google import genai
from google.genai import types

from officer_tools import (
    CITIES,
    csv_reader_tool,
    emi_calculator_tool,
    weather_tool,
    news_tool,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INTENT_TESTS_CSV = os.path.join(BASE_DIR, "intent_tests.csv")
MEMORY_JSON = os.path.join(BASE_DIR, "assistant_memory.json")
MEMORY_RUNS_TXT = os.path.join(BASE_DIR, "memory_runs.txt")

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
VALID_INTENTS = {"loan_lookup", "emi", "weather", "news", "multi", "chitchat"}

TOOL_REGISTRY = {
    "csv_reader_tool": csv_reader_tool,
    "emi_calculator_tool": emi_calculator_tool,
    "weather_tool": weather_tool,
    "news_tool": news_tool,
}

# Individual FunctionDeclarations so the agent selects tools dynamically based on classified intent
DECL_CSV_READER = types.FunctionDeclaration(
    name="csv_reader_tool",
    description="Look up a loan application in loan_apps.csv by app_id (e.g., 'A0042') to get applicant_city, loan_amount_inr, tenure_months, annual_rate_pct, and status.",
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "app_id": types.Schema(
                type=types.Type.STRING,
                description="Loan application ID such as 'A0042'.",
            )
        },
        required=["app_id"],
    ),
)

DECL_EMI_CALC = types.FunctionDeclaration(
    name="emi_calculator_tool",
    description="Calculate monthly EMI in INR (rounded to nearest rupee) given principal, annual_rate_pct, and tenure in months.",
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "principal": types.Schema(type=types.Type.NUMBER, description="Loan principal in INR."),
            "annual_rate_pct": types.Schema(type=types.Type.NUMBER, description="Annual interest rate percentage."),
            "months": types.Schema(type=types.Type.INTEGER, description="Loan tenure in months."),
        },
        required=["principal", "annual_rate_pct", "months"],
    ),
)

DECL_WEATHER = types.FunctionDeclaration(
    name="weather_tool",
    description="Get the next 6 hours rain chance percentage and field visit safety status for an Indian city.",
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "city": types.Schema(
                type=types.Type.STRING,
                description="City name such as 'Ahmedabad', 'Surat', 'Vadodara', 'Rajkot', or 'Gandhinagar'.",
            )
        },
        required=["city"],
    ),
)

DECL_NEWS = types.FunctionDeclaration(
    name="news_tool",
    description="Fetch the top 3 recent Indian news headlines matching a search query.",
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "query": types.Schema(type=types.Type.STRING, description="News search query string."),
        },
        required=["query"],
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


# --- Persistent Memory Management (Part 2) ---
def load_memory(path: str = MEMORY_JSON) -> dict:
    """Load officer assistant memory from assistant_memory.json."""
    default_mem = {
        "looked_up_app_ids": [],
        "last_app_id": None,
        "preferred_city": "Ahmedabad",
        "last_5_questions": [],
    }
    if not os.path.exists(path):
        return default_mem
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for k, v in default_mem.items():
            data.setdefault(k, v)
        return data
    except Exception:
        return default_mem


def save_memory(memory: dict, path: str = MEMORY_JSON) -> None:
    """Persist officer assistant memory to assistant_memory.json."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(memory, f, indent=2)


def resolve_references(user_message: str, memory: dict) -> tuple[str, dict]:
    """
    Resolve coreferences like 'that applicant' -> last looked up app_id,
    and 'my preferred city' -> memory['preferred_city'].
    Returns (resolved_message, resolution_notes).
    """
    resolved = user_message
    notes = {}
    last_id = memory.get("last_app_id")
    pref_city = memory.get("preferred_city")

    if last_id and re.search(
        r"\b(that applicant|that application|this applicant|the applicant|same applicant|last applicant|that loan)\b",
        resolved,
        re.IGNORECASE,
    ):
        resolved = re.sub(
            r"\b(that applicant|that application|this applicant|the applicant|same applicant|last applicant|that loan)\b",
            f"applicant {last_id}",
            resolved,
            flags=re.IGNORECASE,
        )
        notes["resolved_applicant"] = last_id

    if pref_city and re.search(
        r"\b(my preferred city|preferred city|my city|my home city)\b",
        resolved,
        re.IGNORECASE,
    ):
        resolved = re.sub(
            r"\b(my preferred city|preferred city|my city|my home city)\b",
            pref_city,
            resolved,
            flags=re.IGNORECASE,
        )
        notes["resolved_city"] = pref_city

    return resolved, notes


def update_memory_after_turn(
    memory: dict,
    raw_question: str,
    tool_calls: list[dict],
    path: str = MEMORY_JSON,
) -> dict:
    """Update looked_up_app_ids, last_app_id, preferred_city, and last_5_questions, then save."""
    # 1. Update last 5 questions
    q_list = list(memory.get("last_5_questions", []))
    q_list.append(raw_question)
    memory["last_5_questions"] = q_list[-5:]

    # 2. Check explicit preferred city statement in user text (e.g., "preferred city to Surat" or "based in Rajkot")
    pref_match = re.search(
        r"(?:preferred city(?: is| to)?|based in|my city is)\s+([A-Za-z]+)",
        raw_question,
        re.IGNORECASE,
    )
    if pref_match:
        city_candidate = pref_match.group(1).strip().title()
        memory["preferred_city"] = city_candidate

    # 3. Inspect executed tool calls for app_ids and cities
    looked_up = list(memory.get("looked_up_app_ids", []))
    for tc in tool_calls:
        t_name = tc.get("tool")
        t_args = tc.get("arguments", {})
        t_res = tc.get("result", {})

        if t_name == "csv_reader_tool":
            aid = str(t_args.get("app_id", "")).strip().upper()
            if aid:
                if aid in looked_up:
                    looked_up.remove(aid)
                looked_up.append(aid)
                memory["last_app_id"] = aid
            if isinstance(t_res, dict) and t_res.get("ok") and t_res.get("applicant_city") and not pref_match:
                # Keep explicit preferred_city if already set, otherwise note applicant city if none set
                if not memory.get("preferred_city"):
                    memory["preferred_city"] = t_res["applicant_city"]

        elif t_name == "weather_tool":
            w_city = str(t_args.get("city", "")).strip().title()
            if w_city and not pref_match:
                memory["preferred_city"] = w_city

    memory["looked_up_app_ids"] = looked_up
    save_memory(memory, path=path)
    return memory


# --- Part 1: Intent Classification & Tool Selection ---
def classify_intent(client, user_message: str) -> dict:
    """
    Ask Gemini (temperature=0) to classify user_message into one of:
    'loan_lookup', 'emi', 'weather', 'news', 'multi', or 'chitchat'.
    """
    prompt = f"""You are an intent router for an NBFC field officer assistant.
Classify the user's message into EXACTLY ONE of these 6 intent labels:
- "loan_lookup": asking for details, status, city, or record of a single loan application ID (e.g. A0042) with no EMI/weather/news request.
- "emi": asking ONLY to calculate monthly EMI (either from numbers or for an applicant).
- "weather": asking ONLY about rain, weather forecast, or travel safety for a city.
- "news": asking ONLY for news headlines or RBI/NBFC updates.
- "multi": asking for TWO OR MORE distinct tasks in one message (for example: loan lookup + EMI, EMI + weather, lookup + weather + news).
- "chitchat": greetings, thanks, small talk, or general capability questions requiring no database/API tools.

User message: "{user_message}"

Return ONLY valid JSON with keys:
- "intent": one of ["loan_lookup", "emi", "weather", "news", "multi", "chitchat"]
- "reason": one short sentence explaining the classification
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
        ),
    )
    time.sleep(1.5)
    parsed = json.loads((response.text or "{}").strip())
    intent = str(parsed.get("intent", "chitchat")).strip().lower()
    if intent not in VALID_INTENTS:
        intent = "chitchat"
    return {
        "intent": intent,
        "reason": str(parsed.get("reason", "")),
    }


def select_tools_for_intent(intent: str) -> list[types.Tool]:
    """Pick the subset of Gemini tool declarations allowed for the classified intent."""
    if intent == "loan_lookup":
        return [types.Tool(function_declarations=[DECL_CSV_READER])]
    elif intent == "emi":
        # Include csv_reader_tool too in case EMI is requested for an applicant ID like A0042
        return [types.Tool(function_declarations=[DECL_EMI_CALC, DECL_CSV_READER])]
    elif intent == "weather":
        return [types.Tool(function_declarations=[DECL_WEATHER])]
    elif intent == "news":
        return [types.Tool(function_declarations=[DECL_NEWS])]
    elif intent == "multi":
        return [types.Tool(function_declarations=[DECL_CSV_READER, DECL_EMI_CALC, DECL_WEATHER, DECL_NEWS])]
    else:  # chitchat
        return []


def run_officer_turn(client, user_message: str, memory_path: str = MEMORY_JSON, max_hops: int = 5) -> dict:
    """
    Full turn pipeline:
      1. Load persistent memory & resolve references ('that applicant' -> last_app_id)
      2. Classify intent via LLM (loan_lookup | emi | weather | news | multi | chitchat)
      3. Pick tools matching intent and execute function-calling loop at temperature=0
      4. Update and persist assistant_memory.json
    """
    memory = load_memory(memory_path)
    resolved_msg, resolution_notes = resolve_references(user_message, memory)

    intent_obj = classify_intent(client, resolved_msg)
    intent = intent_obj["intent"]
    selected_tools = select_tools_for_intent(intent)

    sys_instruction = (
        "You are a helpful field officer assistant for Sabarmati FinServe NBFC in Gujarat. "
        f"Current officer memory: {json.dumps(memory)}. "
        "Use the provided tools accurately when needed, and give a concise, clear response."
    )

    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=resolved_msg)],
        )
    ]

    tool_calls_made = []
    final_answer = ""

    if not selected_tools:
        # Chitchat intent: no tools selected
        resp = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=0,
                system_instruction=sys_instruction,
            ),
        )
        time.sleep(1.5)
        final_answer = (resp.text or "").strip()
    else:
        for _ in range(max_hops):
            resp = client.models.generate_content(
                model=MODEL_NAME,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0,
                    tools=selected_tools,
                    system_instruction=sys_instruction,
                ),
            )
            time.sleep(1.5)

            cand = resp.candidates[0].content if resp.candidates else None
            if resp.function_calls:
                if cand:
                    contents.append(cand)
                fn_parts = []
                for fc in resp.function_calls:
                    t_name = fc.name
                    t_args = dict(fc.args) if fc.args else {}
                    if t_name in TOOL_REGISTRY:
                        try:
                            t_res = TOOL_REGISTRY[t_name](**t_args)
                        except Exception as exc:
                            t_res = {"ok": False, "error": str(exc)}
                    else:
                        t_res = {"ok": False, "error": f"Tool '{t_name}' not allowed for intent '{intent}'."}

                    tool_calls_made.append({
                        "tool": t_name,
                        "arguments": t_args,
                        "result": t_res,
                    })
                    fn_parts.append(
                        types.Part.from_function_response(
                            name=t_name,
                            response={"result": t_res},
                        )
                    )
                contents.append(types.Content(role="user", parts=fn_parts))
            else:
                final_answer = (resp.text or "").strip()
                break

    updated_memory = update_memory_after_turn(
        memory=memory,
        raw_question=user_message,
        tool_calls=tool_calls_made,
        path=memory_path,
    )

    return {
        "question": user_message,
        "resolved_question": resolved_msg,
        "resolution_notes": resolution_notes,
        "intent": intent,
        "intent_reason": intent_obj["reason"],
        "tool_calls": tool_calls_made,
        "answer": final_answer,
        "memory": updated_memory,
    }


def evaluate_12_intents(client) -> float:
    """Part 1: Test 12 messages from intent_tests.csv and print intent accuracy."""
    with open(INTENT_TESTS_CSV, "r", encoding="utf-8") as f:
        cases = list(csv.DictReader(f))

    evaluated = []
    correct = 0
    print("=== Part 1: Evaluating 12 Intent Test Messages ===")
    for idx, row in enumerate(cases, start=1):
        msg = row["message"].strip()
        exp = row["expected_intent"].strip().lower()
        pred_obj = classify_intent(client, msg)
        pred = pred_obj["intent"]
        is_ok = (pred == exp)
        if is_ok:
            correct += 1

        evaluated.append({
            "message": msg,
            "expected_intent": exp,
            "predicted_intent": pred,
            "correct": is_ok,
        })
        print(f"[{idx:02d}/12] expected={exp:11s} | predicted={pred:11s} | match={is_ok}")

    acc = round((correct / len(cases)) * 100.0, 2) if cases else 0.0
    with open(INTENT_TESTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["message", "expected_intent", "predicted_intent", "correct"])
        writer.writeheader()
        writer.writerows(evaluated)

    print(f"Intent Classification Accuracy: {acc}% ({correct}/{len(cases)})")
    print(f"Updated {INTENT_TESTS_CSV}\n")
    return acc


def run_two_separate_memory_runs() -> None:
    """
    Part 2: Prove cross-run memory persistence by spawning TWO separate Python processes.
    Run 1 looks up A0042 and sets preferred city; Run 2 loads assistant_memory.json
    and resolves 'that applicant' to A0042. Saves full proof to memory_runs.txt.
    """
    if os.path.exists(MEMORY_JSON):
        os.remove(MEMORY_JSON)

    script_path = os.path.abspath(__file__)

    q_run1 = "Look up loan application A0042 and set my preferred city to Surat."
    q_run2 = "What is the monthly EMI for that applicant, and is it safe to visit my preferred city?"

    print("=== Part 2: Executing Two Separate Subprocess Runs for Memory Proof ===")
    res1 = subprocess.run(
        [sys.executable, script_path, "--single-query", q_run1],
        capture_output=True,
        text=True,
        check=True,
    )
    mem_after_1 = load_memory(MEMORY_JSON)

    res2 = subprocess.run(
        [sys.executable, script_path, "--single-query", q_run2],
        capture_output=True,
        text=True,
        check=True,
    )
    mem_after_2 = load_memory(MEMORY_JSON)

    assert mem_after_1["last_app_id"] == "A0042", f"Expected A0042 in Run 1 memory, got {mem_after_1}"
    assert "A0042" in res2.stdout, f"Expected Run 2 to resolve 'that applicant' to A0042! Output:\n{res2.stdout}"

    transcript = [
        "=================================================================",
        "NBFC Officer Assistant — Cross-Run Persistent Memory Proof",
        "=================================================================",
        "",
        "--- SEPARATE PROCESS RUN 1 ---",
        res1.stdout.strip(),
        "",
        "Saved assistant_memory.json after Run 1:",
        json.dumps(mem_after_1, indent=2),
        "",
        "--- SEPARATE PROCESS RUN 2 (Fresh Python Process Loading assistant_memory.json) ---",
        res2.stdout.strip(),
        "",
        "Saved assistant_memory.json after Run 2:",
        json.dumps(mem_after_2, indent=2),
        "",
    ]
    full_text = "\n".join(transcript)
    with open(MEMORY_RUNS_TXT, "w", encoding="utf-8") as f:
        f.write(full_text)

    print(full_text)
    print(f"Saved two-run memory proof to {MEMORY_RUNS_TXT}")


def main():
    parser = argparse.ArgumentParser(description="Sabarmati FinServe NBFC Field Officer Assistant")
    parser.add_argument("--single-query", type=str, help="Run a single query and update assistant_memory.json")
    parser.add_argument("--eval-intents", action="store_true", help="Run 12-message intent evaluation")
    parser.add_argument("--memory-demo", action="store_true", help="Run 2 separate processes to prove memory")
    args = parser.parse_args()

    if args.single_query:
        client = get_client()
        out = run_officer_turn(client, args.single_query)
        print(f"Question:          {out['question']}")
        print(f"Resolved Question: {out['resolved_question']}")
        print(f"Detected Intent:   {out['intent']} ({out['intent_reason']})")
        print(f"Tool Calls:        {json.dumps(out['tool_calls'])}")
        print(f"Assistant Answer:  {out['answer']}")
        return

    if args.eval_intents:
        client = get_client()
        evaluate_12_intents(client)
        return

    if args.memory_demo:
        run_two_separate_memory_runs()
        return

    # Default: run both Part 1 intent evaluation and Part 2 two-run memory proof
    client = get_client()
    evaluate_12_intents(client)
    run_two_separate_memory_runs()


if __name__ == "__main__":
    main()
