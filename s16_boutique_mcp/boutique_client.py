import asyncio
import json
import os
import sys
from datetime import date
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(BASE_DIR, "boutique_server.py")
LOG_JSON = os.path.join(BASE_DIR, "boutique_client_log.json")


def _parse_text(text: str):
    try:
        return json.loads(text)
    except Exception:
        return text


async def main():
    today_str = date.today().isoformat()
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[SERVER_SCRIPT],
    )

    # 10 total MCP calls: 1 resource read + 9 tool calls (including 3 invalid calls)
    planned_calls = [
        {"type": "resource", "uri": "boutique://catalog", "label": "Valid 1: Read catalog resource"},
        {"type": "tool", "name": "price_with_gst", "args": {"item": "Kurti", "qty": 2}, "label": "Valid 2: Price quote Kurti x2"},
        {"type": "tool", "name": "place_order", "args": {"customer": "Aarav", "item": "Kurti", "qty": 2}, "label": "Valid 3: Order Kurti x2"},
        {"type": "tool", "name": "price_with_gst", "args": {"item": "Silk Saree", "qty": 1}, "label": "Valid 4: Price quote Silk Saree x1"},
        {"type": "tool", "name": "place_order", "args": {"customer": "Priya", "item": "Silk Saree", "qty": 1}, "label": "Valid 5: Order Silk Saree x1"},
        {"type": "tool", "name": "place_order", "args": {"customer": "Rohan", "item": "Cotton Shirt", "qty": 3}, "label": "Valid 6: Order Cotton Shirt x3"},
        {"type": "tool", "name": "place_order", "args": {"customer": "Neha", "item": "Unknown Royal Cape", "qty": 1}, "label": "Invalid 1: Unknown item"},
        {"type": "tool", "name": "place_order", "args": {"customer": "Dev", "item": "Dupatta", "qty": 0}, "label": "Invalid 2: Quantity 0"},
        {"type": "tool", "name": "place_order", "args": {"customer": "Isha", "item": "Kurti", "qty": 9999}, "label": "Invalid 3: Quantity above stock"},
        {"type": "tool", "name": "daily_summary", "args": {"order_date": today_str}, "label": "Valid 7: Daily summary"},
    ]

    logs = []
    invalid_ok_false_count = 0

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            for idx, call in enumerate(planned_calls, start=1):
                if call["type"] == "resource":
                    resp = await session.read_resource(call["uri"])
                    raw_text = resp.contents[0].text if resp.contents else ""
                    parsed = _parse_text(raw_text)
                    req_obj = {"method": "resources/read", "uri": call["uri"]}
                else:
                    resp = await session.call_tool(call["name"], arguments=call["args"])
                    raw_text = resp.content[0].text if resp.content else ""
                    parsed = _parse_text(raw_text)
                    req_obj = {"method": "tools/call", "name": call["name"], "arguments": call["args"]}

                if isinstance(parsed, dict) and parsed.get("ok") is False:
                    invalid_ok_false_count += 1

                logs.append({
                    "call_number": idx,
                    "label": call["label"],
                    "request": req_obj,
                    "response": parsed,
                })
                print(f"[{idx:02d}/10] {call['label']} -> ok={parsed.get('ok', True) if isinstance(parsed, dict) else True}")

    assert len(logs) == 10, f"Expected 10 calls, got {len(logs)}"
    assert invalid_ok_false_count == 3, f"Expected 3 invalid calls returning ok=False, got {invalid_ok_false_count}"

    with open(LOG_JSON, "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2)

    print(f"\nSaved 10 client request/response logs (3 invalid verified) to {LOG_JSON}")


if __name__ == "__main__":
    asyncio.run(main())
