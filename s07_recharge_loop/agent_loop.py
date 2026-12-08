import argparse
import csv
import json
import os
import re
import time
import urllib.request
from google import genai
from google.genai import types

from plan_tools import usage_of, recommend_plan, generate_recharge_usage

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MESSAGES_TXT = os.path.join(BASE_DIR, "messages.txt")
LOOP_SESSION_TXT = os.path.join(BASE_DIR, "loop_session.txt")
COMPARISON_CSV = os.path.join(BASE_DIR, "backend_comparison.csv")

VALID_TOOLS = {"usage_of", "recommend_plan"}
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:1b")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")

# Expected tool per message for comparison accuracy scoring
EXPECTED_TOOLS = [
    "usage_of",
    "recommend_plan",
    "usage_of",
    "recommend_plan",
    "usage_of",
    "recommend_plan",
]

_GEMINI_CLIENT = None
_HF_PIPELINE = None


def get_gemini_client():
    global _GEMINI_CLIENT
    if _GEMINI_CLIENT is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY environment variable not set. "
                "Run: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
            )
        _GEMINI_CLIENT = genai.Client(api_key=api_key)
    return _GEMINI_CLIENT


def get_hf_pipeline():
    global _HF_PIPELINE
    if _HF_PIPELINE is None:
        from transformers import pipeline
        _HF_PIPELINE = pipeline("text2text-generation", model="google/flan-t5-small")
    return _HF_PIPELINE


def extract_args_fallback(tool_name: str, message: str) -> dict:
    """Regex helper to extract tool arguments cleanly from a user message."""
    if tool_name == "usage_of":
        m = re.search(r"\bSUB\d{3}\b", message.upper())
        return {"subscriber_id": m.group(0) if m else "SUB001"}
    elif tool_name == "recommend_plan":
        gb_match = re.search(r"(\d+(?:\.\d+)?)\s*gb", message.lower())
        min_match = re.search(r"(\d+)\s*(?:call\s*)?min", message.lower())
        data_gb = float(gb_match.group(1)) if gb_match else 10.0
        calls_min = int(min_match.group(1)) if min_match else 300
        return {"data_gb": data_gb, "calls_min": calls_min}
    return {}


def _parse_json_decision(raw_text: str, message: str) -> dict:
    """Parse JSON decision from LLM output with safe fallback."""
    cleaned = raw_text.strip()
    # Strip markdown fences if present
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()

    try:
        data = json.loads(cleaned)
        tool = str(data.get("tool", "none")).strip().lower()
        if tool not in VALID_TOOLS:
            tool = "none"
        args = data.get("arguments", {})
        if not isinstance(args, dict):
            args = extract_args_fallback(tool, message)
        return {"tool": tool, "arguments": args}
    except json.JSONDecodeError:
        return {"tool": "none", "arguments": {}}


def decide_gemini(message: str) -> dict:
    """Decision backend using Gemini API free tier at temperature=0."""
    client = get_gemini_client()
    prompt = f"""You are a mobile recharge assistant router.
Choose ONE tool for the user message:
1. usage_of — when the user asks to check usage for a subscriber ID (e.g. SUB005). Arguments: {{"subscriber_id": "SUB005"}}
2. recommend_plan — when the user asks to recommend/suggest a recharge plan given data_gb and calls_min. Arguments: {{"data_gb": 18.0, "calls_min": 500}}

User message: "{message}"

Return ONLY valid JSON with keys "tool" and "arguments".
"""
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
        ),
    )
    time.sleep(2)
    return _parse_json_decision(response.text, message)


def decide_ollama(message: str) -> dict:
    """Decision backend using a local small Ollama model at temperature=0."""
    prompt = f"""Choose ONE tool for this mobile recharge message:
- usage_of: look up subscriber usage. Arguments: {{"subscriber_id": "SUB005"}}
- recommend_plan: recommend cheapest plan. Arguments: {{"data_gb": 18.0, "calls_min": 500}}

Message: "{message}"
Reply ONLY with JSON: {{"tool": "<tool_name>", "arguments": {{...}}}}
"""
    payload = json.dumps({
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0},
    }).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return _parse_json_decision(body.get("response", ""), message)
    except Exception as exc:
        print(f"[Ollama warning] {exc}")
        return {"tool": "none", "arguments": {}}


def decide_hf(message: str) -> dict:
    """
    Decision backend using Hugging Face pipeline with google/flan-t5-small.
    Takes only the first word of the model output and falls back to 'none'
    if it is not a valid tool name.
    """
    pipe = get_hf_pipeline()
    prompt = (
        "Choose one tool name: usage_of or recommend_plan.\n"
        "Example: Check usage for SUB001 -> usage_of\n"
        "Example: Recommend a plan for 15 GB and 400 minutes -> recommend_plan\n"
        f"Message: {message}\n"
        "Tool:"
    )
    out = pipe(prompt, max_new_tokens=10, do_sample=False)[0]["generated_text"].strip()

    # Hint: take only the first word and fall back to 'none' if not a tool name
    first_word = out.split()[0].strip(".,:;!?\"'").lower() if out else "none"
    chosen_tool = first_word if first_word in VALID_TOOLS else "none"
    args = extract_args_fallback(chosen_tool, message) if chosen_tool != "none" else {}
    return {"tool": chosen_tool, "arguments": args}


def decide(message: str, backend: str) -> dict:
    if backend == "gemini":
        return decide_gemini(message)
    elif backend == "ollama":
        return decide_ollama(message)
    elif backend == "hf":
        return decide_hf(message)
    else:
        raise ValueError(f"Unsupported backend: {backend}")


def execute_tool(tool_name: str, arguments: dict) -> dict:
    if tool_name == "usage_of":
        return usage_of(arguments.get("subscriber_id", "SUB001"))
    elif tool_name == "recommend_plan":
        return recommend_plan(
            float(arguments.get("data_gb", 10.0)),
            int(arguments.get("calls_min", 300)),
        )
    return {"error": "No valid tool selected."}


def load_messages(path: str = MESSAGES_TXT) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def run_event_loop(backend: str, save_session: bool = True) -> list[dict]:
    """Run perception -> decision -> function call -> output over messages.txt."""
    messages = load_messages()
    session_lines = [f"=== Recharge Agent Event Loop (backend={backend}) ===\n"]
    results = []

    for idx, msg in enumerate(messages, start=1):
        # 1. Perception
        t0 = time.perf_counter()
        # 2. Decision
        decision = decide(msg, backend)
        elapsed = round(time.perf_counter() - t0, 3)

        tool_name = decision["tool"]
        args = decision["arguments"]

        # 3. Function Call
        tool_result = execute_tool(tool_name, args)

        # 4. Output
        block = (
            f"--- Message {idx} ---\n"
            f"Perception: {msg}\n"
            f"Decision:   {json.dumps(decision)}\n"
            f"Tool Call:  {tool_name}({args})\n"
            f"Output:     {json.dumps(tool_result)}\n"
            f"Latency:    {elapsed}s\n"
        )
        print(block)
        session_lines.append(block)

        expected = EXPECTED_TOOLS[idx - 1] if idx - 1 < len(EXPECTED_TOOLS) else "none"
        results.append({
            "backend": backend,
            "message": msg,
            "chosen_tool": tool_name,
            "correct": tool_name == expected,
            "seconds": elapsed,
        })

    if save_session:
        with open(LOOP_SESSION_TXT, "w", encoding="utf-8") as f:
            f.write("\n".join(session_lines))
        print(f"Saved event loop session to {LOOP_SESSION_TXT}")

    return results


def run_all_backends_comparison():
    """Task 3: Run all 6 messages on gemini, ollama, and hf and save backend_comparison.csv."""
    all_rows = []
    for backend in ["gemini", "ollama", "hf"]:
        print(f"\n================ Running backend: {backend} ================")
        save_sess = (backend == "gemini")
        try:
            rows = run_event_loop(backend=backend, save_session=save_sess)
            all_rows.extend(rows)
        except Exception as exc:
            print(f"[{backend} FAILED]: {exc}")
            for msg in load_messages():
                all_rows.append({
                    "backend": backend,
                    "message": msg,
                    "chosen_tool": "none",
                    "correct": False,
                    "seconds": 0.0,
                })

    with open(COMPARISON_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["backend", "message", "chosen_tool", "correct", "seconds"],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nSaved 3-backend comparison to {COMPARISON_CSV}")


def main():
    generate_recharge_usage(80)

    parser = argparse.ArgumentParser(description="Recharge Plan Agent Event Loop")
    parser.add_argument(
        "--backend",
        choices=["gemini", "ollama", "hf"],
        default="gemini",
        help="LLM backend for decide()",
    )
    parser.add_argument(
        "--compare-all",
        action="store_true",
        help="Run all 6 messages across gemini, ollama, and hf and save backend_comparison.csv",
    )
    args = parser.parse_args()

    if args.compare_all:
        run_all_backends_comparison()
    else:
        run_event_loop(backend=args.backend, save_session=True)


if __name__ == "__main__":
    main()
