import asyncio
import csv
import json
import os
import re
import sys
import pandas as pd
import seaborn as sns
from google import genai
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from cars_db_server import init_db

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(BASE_DIR, "cars_db_server.py")
EVAL_CSV = os.path.join(BASE_DIR, "nl2sql_eval.csv")
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")


def get_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable not set. "
            "Run: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
        )
    return genai.Client(api_key=api_key)


def generate_sql_with_llm(client, question: str, schema_info: dict) -> str:
    """Ask Gemini at temperature=0 to write a single SQLite SELECT query for the user's question."""
    prompt = f"""You are an expert SQLite data analyst.
Write ONE valid SQLite SELECT query to answer the user's question about the `cars` table.

Table schema:
{json.dumps(schema_info, indent=2)}

Rules:
- Output ONLY the raw SQL SELECT query (no markdown fences, no explanation, no comments).
- Use `LOWER(origin) = 'usa'`, `'japan'`, or `'europe'` when filtering by origin.
- If the question asks for an average rounded to 2 decimal places, use `ROUND(AVG(...), 2)`.
- Return a single scalar column/row answer.

User question: "{question}"
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0),
    )
    raw = (response.text or "").strip()
    # Strip markdown ```sql ... ``` fences if present
    cleaned = re.sub(r"^```(?:sql)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
    return cleaned


def extract_scalar_answer(run_select_result: dict) -> str:
    """Extract the scalar answer value from run_select's JSON response."""
    if not run_select_result.get("ok"):
        return f"ERROR: {run_select_result.get('error')}"
    rows = run_select_result.get("rows", [])
    if not rows:
        return "EMPTY"
    first_row = rows[0]
    first_val = next(iter(first_row.values()))
    if isinstance(first_val, float):
        return str(round(first_val, 2))
    return str(first_val)


def build_eval_questions(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Build 6 plain-English questions along with ground-truth pandas answers."""
    q1 = "How many cars in total are in the dataset?"
    a1 = str(int(len(df)))

    q2 = "What is the average mpg of cars from Japan, rounded to 2 decimal places?"
    a2 = str(round(float(df[df["origin"].str.lower() == "japan"]["mpg"].mean()), 2))

    q3 = "What is the maximum horsepower among all cars?"
    max_hp = float(df["horsepower"].max())
    a3 = str(int(max_hp)) if max_hp.is_integer() else str(round(max_hp, 2))

    q4 = "How many cars from the USA have 8 cylinders?"
    a4 = str(int(((df["origin"].str.lower() == "usa") & (df["cylinders"] == 8)).sum()))

    q5 = "What is the average weight of European cars, rounded to 2 decimal places?"
    a5 = str(round(float(df[df["origin"].str.lower() == "europe"]["weight"].mean()), 2))

    q6 = "How many cars were built in model year 82 with mpg strictly greater than 30?"
    a6 = str(int(((df["model_year"] == 82) & (df["mpg"] > 30)).sum()))

    return [
        (q1, a1),
        (q2, a2),
        (q3, a3),
        (q4, a4),
        (q5, a5),
        (q6, a6),
    ]


def values_match(agent_ans: str, pandas_ans: str) -> bool:
    """Compare string or numeric equality (handling e.g. '230.0' vs '230')."""
    if agent_ans.strip() == pandas_ans.strip():
        return True
    try:
        return abs(float(agent_ans) - float(pandas_ans)) < 1e-6
    except ValueError:
        return False


async def main():
    init_db()
    df = sns.load_dataset("mpg")
    eval_pairs = build_eval_questions(df)
    client = get_client()

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[SERVER_SCRIPT],
    )

    rows = []
    matches_count = 0

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            # Get schema from describe_table tool
            desc_resp = await session.call_tool("describe_table", arguments={})
            schema_info = json.loads(desc_resp.content[0].text)

            for idx, (question, pandas_ans) in enumerate(eval_pairs, start=1):
                gen_sql = generate_sql_with_llm(client, question, schema_info)
                await asyncio.sleep(2.5)

                exec_resp = await session.call_tool("run_select", arguments={"sql": gen_sql})
                exec_data = json.loads(exec_resp.content[0].text)
                agent_ans = extract_scalar_answer(exec_data)

                is_match = values_match(agent_ans, pandas_ans)
                if is_match:
                    matches_count += 1

                rows.append({
                    "question": question,
                    "generated_sql": gen_sql,
                    "agent_answer": agent_ans,
                    "pandas_answer": pandas_ans,
                    "match": is_match,
                })
                print(
                    f"[{idx}/6] match={is_match} | agent={agent_ans} | pandas={pandas_ans}\n"
                    f"      SQL: {gen_sql}"
                )

    with open(EVAL_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["question", "generated_sql", "agent_answer", "pandas_answer", "match"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nNL2SQL Accuracy: {matches_count}/{len(eval_pairs)}")
    print(f"Saved evaluation results to {EVAL_CSV}")


if __name__ == "__main__":
    asyncio.run(main())
