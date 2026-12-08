import csv
import json
import os
import time
from google import genai
from google.genai import types

from autofare import estimate_fare, split_fare, tip_suggestion

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCHEMA_JSON = os.path.join(BASE_DIR, "autofare_tools.json")
TOOL_CALLS_LOG = os.path.join(BASE_DIR, "tool_calls_log.json")
SCHEMA_QUALITY_CSV = os.path.join(BASE_DIR, "schema_quality.csv")

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

TOOL_REGISTRY = {
    "estimate_fare": estimate_fare,
    "split_fare": split_fare,
    "tip_suggestion": tip_suggestion,
}

# 8 test ride prompts with expected tool
RIDE_PROMPTS = [
    ("My ride was 7.2 km with 6 minutes waiting at night, what do I pay?", "estimate_fare"),
    ("How much for a 4 km daytime auto ride from Gota to SG Highway with 2 minutes waiting?", "estimate_fare"),
    ("Estimate fare for a short 1.2 km trip in the afternoon with no waiting.", "estimate_fare"),
    ("Three of us shared an auto and the meter showed Rs 165. How much per person?", "split_fare"),
    ("Split a Rs 240 auto fare equally between 4 friends.", "split_fare"),
    ("We paid Rs 90 total for two riders, what is each rider's share?", "split_fare"),
    ("My auto bill came to Rs 180, how much should I tip the driver?", "tip_suggestion"),
    ("What is a good tip for a Rs 50 auto ride?", "tip_suggestion"),
]

VAGUE_DESCRIPTIONS = {
    "estimate_fare": "does fare stuff",
    "split_fare": "handles money for people",
    "tip_suggestion": "gives extra amount",
}

PRECISE_DESCRIPTIONS = {
    "estimate_fare": (
        "Calculate the total Ahmedabad auto-rickshaw fare in INR. "
        "Use ONLY when given ride distance in kilometers (distance_km), waiting time in minutes "
        "(waiting_minutes), and night flag (is_night: true/false) to estimate trip cost."
    ),
    "split_fare": (
        "Divide an already-known total fare in INR equally among multiple passengers (riders). "
        "Use ONLY when the user asks for each person's share of a total fare."
    ),
    "tip_suggestion": (
        "Recommend a driver tip in INR (5% of total fare, minimum Rs 5). "
        "Use ONLY when the user asks how much tip to pay on a given total fare."
    ),
}

TYPE_MAP = {
    "object": types.Type.OBJECT,
    "number": types.Type.NUMBER,
    "integer": types.Type.INTEGER,
    "boolean": types.Type.BOOLEAN,
    "string": types.Type.STRING,
    "array": types.Type.ARRAY,
}


def get_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable not set. "
            "Run: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
        )
    return genai.Client(api_key=api_key)


def to_gemini_schema(param_schema: dict) -> types.Schema:
    """Convert standard JSON schema dict into google.genai.types.Schema."""
    props = {}
    for prop_name, prop_def in param_schema.get("properties", {}).items():
        props[prop_name] = types.Schema(
            type=TYPE_MAP[prop_def["type"]],
            description=prop_def.get("description", ""),
        )
    return types.Schema(
        type=TYPE_MAP[param_schema["type"]],
        properties=props,
        required=param_schema.get("required", []),
    )


def build_gemini_tools(schemas: list[dict], description_overrides: dict | None = None) -> list[types.Tool]:
    declarations = []
    for s in schemas:
        name = s["name"]
        desc = description_overrides[name] if description_overrides else s["description"]
        declarations.append(
            types.FunctionDeclaration(
                name=name,
                description=desc,
                parameters=to_gemini_schema(s["parameters"]),
            )
        )
    return [types.Tool(function_declarations=declarations)]


def call_with_tools(client, prompt: str, tools: list[types.Tool]) -> tuple[str, dict]:
    """Send prompt to Gemini at temperature=0 and return (chosen_tool_name, args_dict)."""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            tools=tools,
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="AUTO")
            ),
        ),
    )
    time.sleep(3)

    if response.function_calls:
        fc = response.function_calls[0]
        return fc.name, dict(fc.args) if fc.args else {}
    return "NONE", {}


def main():
    client = get_client()

    with open(SCHEMA_JSON, "r", encoding="utf-8") as f:
        base_schemas = json.load(f)

    # --- Task 2: Run 8 prompts using autofare_tools.json and save tool_calls_log.json ---
    print("=== Task 2: Running 8 prompts with autofare_tools.json ===")
    base_tools = build_gemini_tools(base_schemas)
    log_entries = []

    for idx, (prompt, expected) in enumerate(RIDE_PROMPTS, start=1):
        chosen_tool, args = call_with_tools(client, prompt, base_tools)
        tool_output = None
        if chosen_tool in TOOL_REGISTRY:
            try:
                tool_output = TOOL_REGISTRY[chosen_tool](**args)
            except Exception as exc:
                tool_output = f"Error executing tool: {exc}"

        log_entries.append({
            "prompt": prompt,
            "expected_tool": expected,
            "chosen_tool": chosen_tool,
            "arguments": args,
            "tool_output": tool_output,
        })
        print(f"[{idx}/8] {chosen_tool}({args}) -> {tool_output}")

    with open(TOOL_CALLS_LOG, "w", encoding="utf-8") as f:
        json.dump(log_entries, f, indent=2)
    print(f"Saved tool call log to {TOOL_CALLS_LOG}\n")

    # --- Task 3: Compare Vague vs Precise tool descriptions ---
    print("=== Task 3: Comparing Vague vs Precise Descriptions ===")
    vague_tools = build_gemini_tools(base_schemas, VAGUE_DESCRIPTIONS)
    precise_tools = build_gemini_tools(base_schemas, PRECISE_DESCRIPTIONS)

    comparison_rows = []
    vague_correct = 0
    precise_correct = 0

    for idx, (prompt, expected) in enumerate(RIDE_PROMPTS, start=1):
        vague_choice, _ = call_with_tools(client, prompt, vague_tools)
        precise_choice, _ = call_with_tools(client, prompt, precise_tools)

        if vague_choice == expected:
            vague_correct += 1
        if precise_choice == expected:
            precise_correct += 1

        comparison_rows.append({
            "prompt": prompt,
            "expected_tool": expected,
            "vague_choice": vague_choice,
            "precise_choice": precise_choice,
        })
        print(f"[{idx}/8] expected={expected} | vague={vague_choice} | precise={precise_choice}")

    with open(SCHEMA_QUALITY_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["prompt", "expected_tool", "vague_choice", "precise_choice"],
        )
        writer.writeheader()
        writer.writerows(comparison_rows)

    print(f"\nResults Summary:")
    print(f" - Vague descriptions correct:   {vague_correct}/{len(RIDE_PROMPTS)}")
    print(f" - Precise descriptions correct: {precise_correct}/{len(RIDE_PROMPTS)}")
    print(f"Saved schema quality comparison to {SCHEMA_QUALITY_CSV}")


if __name__ == "__main__":
    main()
