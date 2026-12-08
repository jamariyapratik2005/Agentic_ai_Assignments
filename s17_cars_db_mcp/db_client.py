import asyncio
import json
import os
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from cars_db_server import init_db

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(BASE_DIR, "cars_db_server.py")
OUTPUT_TXT = os.path.join(BASE_DIR, "db_tool_check.txt")


async def main():
    db_path = init_db()
    print(f"Initialized SQLite database at {db_path}")

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[SERVER_SCRIPT],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            desc_resp = await session.call_tool("describe_table", arguments={})
            desc_data = json.loads(desc_resp.content[0].text)

            cars_resp = await session.call_tool(
                "cars_by_origin",
                arguments={"origin": "japan", "min_mpg": 35.0},
            )
            cars_data = json.loads(cars_resp.content[0].text)

    report = [
        "=== Cars DB MCP Tool Check ===",
        "",
        "1. describe_table():",
        json.dumps(desc_data, indent=2),
        "",
        "2. cars_by_origin(origin='japan', min_mpg=35.0):",
        json.dumps(cars_data, indent=2),
        "",
    ]
    output_text = "\n".join(report)

    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        f.write(output_text)

    print(output_text)
    print(f"Saved output to {OUTPUT_TXT}")


if __name__ == "__main__":
    asyncio.run(main())
