import asyncio
import json
import os
import sys
from pathlib import Path
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.prebuilt import create_react_agent
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

BASE_DIR = Path(__file__).resolve().parent
SERVER_SCRIPT = str(BASE_DIR / "notes_fs_server.py")
SANDBOX_DIR = BASE_DIR / "notes_sandbox"
TRANSCRIPT_MD = str(BASE_DIR / "fs_agent_transcript.md")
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
    # Remove summary_01.md if re-running so write_note succeeds cleanly
    summary_file = SANDBOX_DIR / "summary_01.md"
    if summary_file.exists():
        summary_file.unlink()

    llm = get_llm()
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[SERVER_SCRIPT],
    )

    requests_4 = [
        "List all available study notes in the sandbox.",
        "Which notes mention normalisation?",
        "Read 01_dbms_normalisation.md and summarise my best note into summary_01.md.",
        "Search my notes for 'regression' and give a concise 2-sentence overview of what I studied.",
    ]

    md_lines = [
        "# Sandboxed Notes Filesystem MCP Agent Transcript",
        "",
        f"- **Model:** `{MODEL_NAME}` (`temperature=0`)",
        "- **MCP Tools:** `list_notes`, `read_note`, `search_notes`, `write_note`",
        "",
    ]

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            mcp_tools = await load_mcp_tools(session)

            sys_prompt = SystemMessage(
                content=(
                    "You are a study notes assistant connected to a sandboxed markdown filesystem via MCP tools "
                    "(`list_notes`, `read_note`, `search_notes`, `write_note`). "
                    "Always use the tools to inspect, search, read, or write '.md' notes inside the sandbox."
                )
            )
            agent = create_react_agent(llm, mcp_tools, prompt=sys_prompt)

            for idx, user_q in enumerate(requests_4, start=1):
                print(f"\n[Request {idx}/4] User: {user_q}")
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
