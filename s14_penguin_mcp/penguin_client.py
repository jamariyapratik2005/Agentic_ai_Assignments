import asyncio
import json
import os
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(BASE_DIR, "penguin_server.py")
OUTPUT_JSON = os.path.join(BASE_DIR, "mcp_first_run.json")


def _parse_text_or_json(text: str):
    try:
        return json.loads(text)
    except Exception:
        return text


def _serialize_tool_result(res) -> dict:
    items = []
    for block in getattr(res, "content", []):
        txt = getattr(block, "text", None)
        items.append({
            "type": getattr(block, "type", "text"),
            "text": txt,
            "parsed": _parse_text_or_json(txt) if txt is not None else None,
        })
    return {
        "isError": bool(getattr(res, "isError", False)),
        "content": items,
    }


async def run_client():
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[SERVER_SCRIPT],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            init_result = await session.initialize()

            # 1. List tools, resources, and prompts
            tools_resp = await session.list_tools()
            resources_resp = await session.list_resources()
            prompts_resp = await session.list_prompts()

            # 2. Read penguins://summary resource
            summary_resp = await session.read_resource("penguins://summary")

            # 3. Call both tools with 'Adelie' and 'Biscoe'
            adelie_resp = await session.call_tool("species_stats", arguments={"species": "Adelie"})
            biscoe_resp = await session.call_tool("island_count", arguments={"island": "Biscoe"})

            # 4. Also render the compare_species prompt
            prompt_resp = await session.get_prompt(
                "compare_species",
                arguments={"species_a": "Adelie", "species_b": "Gentoo"},
            )

            output_payload = {
                "server_info": {
                    "name": getattr(init_result.serverInfo, "name", "PenguinExplorer"),
                    "version": getattr(init_result.serverInfo, "version", "unknown"),
                    "protocolVersion": getattr(init_result, "protocolVersion", "unknown"),
                },
                "tools": [
                    {
                        "name": t.name,
                        "description": t.description,
                        "inputSchema": t.inputSchema,
                    }
                    for t in tools_resp.tools
                ],
                "resources": [
                    {
                        "uri": str(r.uri),
                        "name": r.name,
                        "description": r.description,
                        "mimeType": r.mimeType,
                    }
                    for r in resources_resp.resources
                ],
                "prompts": [
                    {
                        "name": p.name,
                        "description": p.description,
                        "arguments": [
                            {
                                "name": a.name,
                                "description": a.description,
                                "required": a.required,
                            }
                            for a in (p.arguments or [])
                        ],
                    }
                    for p in prompts_resp.prompts
                ],
                "resource_penguins_summary": [
                    {
                        "uri": str(c.uri),
                        "mimeType": c.mimeType,
                        "text": c.text,
                        "parsed": _parse_text_or_json(c.text) if getattr(c, "text", None) else None,
                    }
                    for c in summary_resp.contents
                ],
                "tool_call_species_stats_Adelie": _serialize_tool_result(adelie_resp),
                "tool_call_island_count_Biscoe": _serialize_tool_result(biscoe_resp),
                "prompt_compare_species": [
                    {
                        "role": m.role,
                        "text": getattr(m.content, "text", str(m.content)),
                    }
                    for m in prompt_resp.messages
                ],
            }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    print(f"Saved MCP client session output to {OUTPUT_JSON}")
    print("Tools:", [t["name"] for t in output_payload["tools"]])
    print("Resources:", [r["uri"] for r in output_payload["resources"]])
    print("Prompts:", [p["name"] for p in output_payload["prompts"]])
    print("Adelie stats:", output_payload["tool_call_species_stats_Adelie"]["content"][0]["parsed"])
    print("Biscoe count:", output_payload["tool_call_island_count_Biscoe"]["content"][0]["parsed"])


if __name__ == "__main__":
    asyncio.run(run_client())
