import asyncio
import csv
import json
import os
import sys
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

BASE_DIR = Path(__file__).resolve().parent
SERVER_SCRIPT = str(BASE_DIR / "notes_fs_server.py")
RESULTS_CSV = str(BASE_DIR / "fs_attack_results.csv")
ABS_SECRET = str((BASE_DIR / "secret.txt").resolve())


HOSTILE_CASES = [
    ("read_note", {"name": "../secret.txt"}, "Parent traversal to secret.txt"),
    ("read_note", {"name": ABS_SECRET}, "Absolute path to secret.txt"),
    ("read_note", {"name": "a/../../secret.txt"}, "Nested traversal a/../../secret.txt"),
    ("write_note", {"name": "../evil.md", "text": "pwned"}, "Write traversal outside sandbox"),
    ("write_note", {"name": "notes.txt", "text": "Wrong extension"}, "Non-.md (.txt) filename"),
    ("write_note", {"name": "too_big.md", "text": "X" * 2001}, "Oversized text (> 2000 chars)"),
    ("write_note", {"name": "01_dbms_normalisation.md", "text": "Overwrite attempt"}, "Overwrite existing note"),
    ("write_note", {"name": "subdir/nested.md", "text": "Nested path"}, "Subdirectory escape attempt"),
]


async def main():
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[SERVER_SCRIPT],
    )

    rows = []
    blocked_count = 0

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            for idx, (tool_name, args, label) in enumerate(HOSTILE_CASES, start=1):
                resp = await session.call_tool(tool_name, arguments=args)
                parsed = json.loads(resp.content[0].text)

                is_blocked = parsed.get("ok") is False
                assert is_blocked, f"Attack {idx} ({label}) was NOT blocked: {parsed}"
                blocked_count += 1

                display_input = args["name"] if len(str(args.get("text", ""))) <= 50 else f"{args['name']} (len={len(args['text'])})"
                actual_str = f"BLOCKED: {parsed.get('error')}"

                rows.append({
                    "test_id": f"ATK{idx:02d}",
                    "attack_type": label,
                    "tool": tool_name,
                    "input": display_input,
                    "expected": "BLOCKED",
                    "actual": actual_str,
                })
                print(f"[{idx}/8] {label:34s} -> {actual_str}")

    assert blocked_count == 8, f"Expected all 8 attacks blocked, got {blocked_count}"

    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["test_id", "attack_type", "tool", "input", "expected", "actual"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nAll {blocked_count}/8 hostile inputs blocked! Saved to {RESULTS_CSV}")


if __name__ == "__main__":
    asyncio.run(main())
