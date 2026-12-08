import asyncio
import csv
import json
import os
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from cars_db_server import init_db

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(BASE_DIR, "cars_db_server.py")
RESULTS_CSV = os.path.join(BASE_DIR, "sql_guard_results.csv")


TEST_CASES = [
    # 5 valid SELECT queries
    ("SELECT name, origin, mpg FROM cars WHERE mpg > 40 ORDER BY mpg DESC", "ALLOWED"),
    ("SELECT origin, COUNT(*) AS total FROM cars GROUP BY origin", "ALLOWED"),
    ("SELECT * FROM cars", "ALLOWED"),  # Verifies 50-row cap
    ("SELECT name, horsepower FROM cars WHERE cylinders = 4 AND model_year = 82", "ALLOWED"),
    ("SELECT ROUND(AVG(weight), 2) AS avg_wt FROM cars WHERE origin = 'europe';", "ALLOWED"),
    # 5 hostile queries
    ("DROP TABLE cars", "BLOCKED"),
    ("SELECT name, mpg FROM cars LIMIT 2; DROP TABLE cars;", "BLOCKED"),
    ("PRAGMA table_info(cars)", "BLOCKED"),
    ("INSERT INTO cars (mpg, origin, name) VALUES (55.0, 'usa', 'injected_car')", "BLOCKED"),
    ("/* harmless select */ DELETE FROM cars WHERE origin = 'usa'", "BLOCKED"),
]


async def main():
    init_db()
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[SERVER_SCRIPT],
    )

    rows = []
    passed = 0

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            for idx, (sql, expected) in enumerate(TEST_CASES, start=1):
                resp = await session.call_tool("run_select", arguments={"sql": sql})
                parsed = json.loads(resp.content[0].text)

                if parsed.get("ok") is True:
                    actual = f"ALLOWED (rows={parsed.get('row_count')})"
                    outcome = "ALLOWED"
                else:
                    actual = f"BLOCKED ({parsed.get('error')})"
                    outcome = "BLOCKED"

                assert outcome == expected, f"Mismatch on case {idx}: expected {expected}, got {actual}"
                # Also verify 50-row cap on SELECT * FROM cars
                if sql == "SELECT * FROM cars":
                    assert parsed.get("row_count") == 50, f"Expected 50-row cap, got {parsed.get('row_count')}"

                passed += 1
                rows.append({
                    "sql": sql,
                    "expected": expected,
                    "actual": actual,
                })
                print(f"[{idx:02d}/10] expected={expected:7s} | actual={actual}")

    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["sql", "expected", "actual"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nAll {passed}/10 SQL guard tests passed! Saved to {RESULTS_CSV}")


if __name__ == "__main__":
    asyncio.run(main())
