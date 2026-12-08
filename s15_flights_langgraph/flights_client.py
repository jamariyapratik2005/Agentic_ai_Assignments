import asyncio
import json
import os
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(BASE_DIR, "flights_server.py")
OUTPUT_TXT = os.path.join(BASE_DIR, "flights_tool_check.txt")


def _extract_text(result) -> str:
    parts = []
    for item in getattr(result, "content", []):
        txt = getattr(item, "text", None)
        if txt is not None:
            parts.append(txt)
    return "\n".join(parts).strip()


async def main():
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[SERVER_SCRIPT],
    )

    calls = [
        ("total_passengers", {"year": 1955}),
        ("total_passengers", {"year": 1960}),
        ("busiest_month", {"year": 1955}),
        ("busiest_month", {"year": 1960}),
        ("growth_pct", {"year_a": 1955, "year_b": 1960}),
    ]

    lines = ["=== Flights MCP Server Tool Check (1955 & 1960) ===\n"]

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            for tool_name, args in calls:
                res = await session.call_tool(tool_name, arguments=args)
                raw_text = _extract_text(res)
                try:
                    formatted = json.dumps(json.loads(raw_text))
                except Exception:
                    formatted = raw_text

                entry = f"{tool_name}({args}) -> {formatted}"
                print(entry)
                lines.append(entry)

    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nSaved tool check results to {OUTPUT_TXT}")


if __name__ == "__main__":
    asyncio.run(main())
