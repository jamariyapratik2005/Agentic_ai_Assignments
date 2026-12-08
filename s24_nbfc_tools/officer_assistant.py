import json
import os
import time
from google import genai
from google.genai import types

from officer_tools import (
    csv_reader_tool,
    emi_calculator_tool,
    weather_tool,
    news_tool,
    WEATHER_SAMPLE_JSON,
    NEWS_SAMPLE_JSON,
    save_live_samples,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SINGLE_TOOL_LOG = os.path.join(BASE_DIR, "single_tool_log.json")
MULTI_TOOL_TRACES = os.path.join(BASE_DIR, "multi_tool_traces.json")

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

TOOL_REGISTRY = {
    "csv_reader_tool": csv_reader_tool,
    "emi_calculator_tool": emi_calculator_tool,
    "weather_tool": weather_tool,
    "news_tool": news_tool,
}

TOOL_DECLARATIONS = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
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
            ),
            types.FunctionDeclaration(
                name="emi_calculator_tool",
                description="Calculate the monthly EMI in INR (rounded to nearest rupee) given principal, annual_rate_pct, and tenure in months.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "principal": types.Schema(
                            type=types.Type.NUMBER,
                            description="Loan principal amount in INR.",
                        ),
                        "annual_rate_pct": types.Schema(
                            type=types.Type.NUMBER,
                            description="Annual interest rate percentage (e.g., 14.5).",
                        ),
                        "months": types.Schema(
                            type=types.Type.INTEGER,
                            description="Loan tenure in months (e.g., 36).",
                        ),
                    },
                    required=["principal", "annual_rate_pct", "months"],
                ),
            ),
            types.FunctionDeclaration(
                name="weather_tool",
                description="Get the next 6 hours rain chance percentage and field visit safety status for an Indian city.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "city": types.Schema(
                            type=types.Type.STRING,
                            description="City name such as 'Rajkot', 'Ahmedabad', 'Surat', 'Vadodara', or 'Gandhinagar'.",
                        )
                    },
                    required=["city"],
                ),
            ),
            types.FunctionDeclaration(
                name="news_tool",
                description="Fetch the top 3 recent Indian news headlines matching a search query (e.g., 'RBI repo rate').",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "query": types.Schema(
                            type=types.Type.STRING,
                            description="News search query string.",
                        )
                    },
                    required=["query"],
                ),
            ),
        ]
    )
]


def get_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable not set. "
            "Run: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
        )
    return genai.Client(api_key=api_key)


def run_assistant_turn(client, question: str, max_hops: int = 6) -> dict:
    """
    Run a function-calling loop at temperature=0 for a field officer request.
    Captures every reasoning step, tool call, arguments, result, and final answer.
    """
    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=question)],
        )
    ]

    steps = []
    final_answer = ""

    for hop in range(1, max_hops + 1):
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=0,
                tools=TOOL_DECLARATIONS,
                system_instruction=(
                    "You are a field officer assistant for Sabarmati FinServe NBFC in Gujarat. "
                    "Use the provided tools (`csv_reader_tool`, `emi_calculator_tool`, `weather_tool`, `news_tool`) "
                    "accurately to retrieve loan details, compute EMIs, check 6-hour rain forecasts, and fetch news. "
                    "Briefly state your reasoning before calling tools, and synthesize a clear final response."
                ),
            ),
        )
        time.sleep(2.5)

        candidate_content = response.candidates[0].content if response.candidates else None
        reasoning_texts = []
        if candidate_content and candidate_content.parts:
            for part in candidate_content.parts:
                if getattr(part, "text", None):
                    reasoning_texts.append(part.text.strip())

        if response.function_calls:
            if candidate_content:
                contents.append(candidate_content)

            fn_response_parts = []
            for fc in response.function_calls:
                t_name = fc.name
                t_args = dict(fc.args) if fc.args else {}

                if t_name in TOOL_REGISTRY:
                    try:
                        t_result = TOOL_REGISTRY[t_name](**t_args)
                    except Exception as exc:
                        t_result = {"ok": False, "error": str(exc)}
                else:
                    t_result = {"ok": False, "error": f"Unknown tool: {t_name}"}

                steps.append({
                    "step": len(steps) + 1,
                    "hop": hop,
                    "reasoning": " ".join(reasoning_texts) if reasoning_texts else f"Calling {t_name} to gather required information.",
                    "tool": t_name,
                    "arguments": t_args,
                    "result": t_result,
                })

                fn_response_parts.append(
                    types.Part.from_function_response(
                        name=t_name,
                        response={"result": t_result},
                    )
                )

            contents.append(types.Content(role="user", parts=fn_response_parts))
        else:
            final_answer = (response.text or "").strip()
            steps.append({
                "step": len(steps) + 1,
                "hop": hop,
                "reasoning": "All required tool outputs received; synthesizing final field officer response.",
                "tool": "final_answer",
                "arguments": {},
                "result": final_answer,
            })
            break

    return {
        "question": question,
        "steps": steps,
        "final_answer": final_answer,
    }


def run_part3_single_tool_questions(client) -> None:
    """Part 3: Run 8 single-tool questions and save question, tool, arguments, result to single_tool_log.json."""
    single_questions = [
        "Look up the loan application details for app A0042.",
        "Check the status and applicant city for loan application A0105.",
        "Calculate the monthly EMI for a principal of Rs 200000 at 14% annual rate for 36 months.",
        "What is the EMI for Rs 450000 at 11.5% annual interest over 60 months?",
        "What is the rain chance in Rajkot today for the next 6 hours?",
        "Check if there is any rain expected in Ahmedabad over the next 6 hours.",
        "Share 3 latest news headlines about RBI repo rate.",
        "Fetch 3 news headlines on NBFC loans in India.",
    ]

    logs = []
    print("=== Part 3: Running 8 single-tool questions ===")
    for idx, q in enumerate(single_questions, start=1):
        trace = run_assistant_turn(client, q)
        tool_steps = [s for s in trace["steps"] if s["tool"] != "final_answer"]
        first_call = tool_steps[0] if tool_steps else {"tool": "NONE", "arguments": {}, "result": trace["final_answer"]}

        entry = {
            "question": q,
            "tool": first_call["tool"],
            "arguments": first_call["arguments"],
            "result": first_call["result"],
            "final_answer": trace["final_answer"],
        }
        logs.append(entry)
        print(f"[{idx}/8] tool={entry['tool']} | args={entry['arguments']}")

    with open(SINGLE_TOOL_LOG, "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2)
    print(f"Saved 8 single-tool logs to {SINGLE_TOOL_LOG}\n")


def run_part4_multi_tool_requests(client) -> None:
    """Part 4: Run 3 multi-tool requests and save every reasoning step and tool call to multi_tool_traces.json."""
    multi_questions = [
        "For A0042, give the EMI, tell me if Rajkot is safe to visit in the next 6 hours, and share any RBI repo rate news.",
        "Look up loan application A0015, calculate its monthly EMI, check the 6-hour rain forecast in its applicant_city, and get news on MSME credit in India.",
        "Check application A0088, compute its monthly EMI, check rain chance in Surat for field verification, and share headlines on digital lending.",
    ]

    traces = []
    print("=== Part 4: Running 3 multi-tool requests ===")
    for idx, q in enumerate(multi_questions, start=1):
        trace = run_assistant_turn(client, q)
        traces.append(trace)
        tools_used = [s["tool"] for s in trace["steps"] if s["tool"] != "final_answer"]
        print(f"[{idx}/3] Tools called ({len(tools_used)}): {tools_used}")
        print(f"      Answer: {trace['final_answer'][:110]}")

    with open(MULTI_TOOL_TRACES, "w", encoding="utf-8") as f:
        json.dump(traces, f, indent=2)
    print(f"\nSaved 3 multi-tool traces to {MULTI_TOOL_TRACES}")


def main():
    if not (os.path.exists(WEATHER_SAMPLE_JSON) and os.path.exists(NEWS_SAMPLE_JSON)):
        save_live_samples()

    client = get_client()
    run_part3_single_tool_questions(client)
    run_part4_multi_tool_requests(client)


if __name__ == "__main__":
    main()
