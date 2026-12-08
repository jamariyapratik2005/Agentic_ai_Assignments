import asyncio
import json
import os
import sys
from datetime import date
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.prebuilt import create_react_agent
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(BASE_DIR, "boutique_server.py")
TRANSCRIPT_MD = os.path.join(BASE_DIR, "boutique_agent_run.md")
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")


def get_llm():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable not set. "
            "Run: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
        )
    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=api_key,
        temperature=0,
    )


def _extract_text(content) -> str:
    if isinstance(content, list):
        return " ".join(
            part.get("text", str(part)) if isinstance(part, dict) else str(part)
            for part in content
        ).strip()
    return str(content).strip()


async def main():
    today_str = date.today().isoformat()
    llm = get_llm()

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[SERVER_SCRIPT],
    )

    requests_4 = [
        "What is the total price with GST for 3 Cotton Shirts?",
        "Order 2 kurtis for Meera and tell me the bill.",
        "Place an order for 1 Silk Saree for Kavya and confirm remaining stock.",
        f"Give me the daily summary for {today_str} including total orders, units, and revenue with GST.",
    ]

    md_lines = [
        "# Zari & Loom Tailoring Boutique — MCP Agent Transcript",
        "",
        f"- **Date:** {today_str}",
        f"- **Model:** `{MODEL_NAME}` (`temperature=0`)",
        "- **MCP Tools:** `price_with_gst`, `place_order`, `daily_summary`",
        "",
    ]

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            # Read catalog resource so system prompt knows exact catalog items
            cat_res = await session.read_resource("boutique://catalog")
            catalog_text = cat_res.contents[0].text if cat_res.contents else "{}"

            mcp_tools = await load_mcp_tools(session)
            sys_prompt = SystemMessage(
                content=(
                    "You are the billing and order assistant for Zari & Loom Tailoring Boutique. "
                    "Always use the connected MCP tools (`price_with_gst`, `place_order`, `daily_summary`) "
                    "to compute prices, place orders, or check daily summaries. "
                    f"Today's date is {today_str}. Here is the current boutique catalog:\n{catalog_text}"
                )
            )
            agent = create_react_agent(llm, mcp_tools, prompt=sys_prompt)

            for idx, user_q in enumerate(requests_4, start=1):
                print(f"\n[Run {idx}/4] User: {user_q}")
                result = await agent.ainvoke({"messages": [("user", user_q)]})
                messages = result.get("messages", [])

                tool_trace = []
                for m in messages:
                    if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
                        for tc in m.tool_calls:
                            tool_trace.append({
                                "tool": tc.get("name"),
                                "args": tc.get("args"),
                            })
                    elif isinstance(m, ToolMessage):
                        tool_trace.append({
                            "tool_output": _extract_text(m.content),
                        })

                final_answer = _extract_text(messages[-1].content) if messages else ""
                print(f"  Assistant: {final_answer}")

                md_lines.append(f"## Request {idx}")
                md_lines.append(f"**User:** {user_q}")
                md_lines.append("")
                md_lines.append("**Tool Calls & Responses:**")
                md_lines.append("```json")
                md_lines.append(json.dumps(tool_trace, indent=2))
                md_lines.append("```")
                md_lines.append("")
                md_lines.append(f"**Assistant:** {final_answer}")
                md_lines.append("")

                await asyncio.sleep(2.5)

    with open(TRANSCRIPT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"\nSaved 4-request transcript to {TRANSCRIPT_MD}")


if __name__ == "__main__":
    asyncio.run(main())
