import asyncio
import csv
import os
import socket
import sys
import time
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from penguin_server import species_stats

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(BASE_DIR, "penguin_server.py")
TIMING_CSV = os.path.join(BASE_DIR, "transport_timing.csv")

NUM_CALLS = 20
SPECIES_CYCLE = ["Adelie", "Chinstrap", "Gentoo"]
HTTP_URL = os.environ.get("MCP_HTTP_URL", "http://127.0.0.1:8000/mcp")
SSE_URL = os.environ.get("MCP_SSE_URL", "http://127.0.0.1:8000/sse")


def check_port_open(host: str = "127.0.0.1", port: int = 8000) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        return sock.connect_ex((host, port)) == 0


def time_plain_python(n_calls: int = NUM_CALLS) -> tuple[float, float]:
    t0 = time.perf_counter()
    for i in range(n_calls):
        sp = SPECIES_CYCLE[i % len(SPECIES_CYCLE)]
        res = species_stats(sp)
        assert "mean_bill_length_mm" in res
    total_sec = time.perf_counter() - t0
    avg_ms = (total_sec / n_calls) * 1000.0
    return total_sec, avg_ms


async def time_stdio(n_calls: int = NUM_CALLS) -> tuple[float, float]:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[SERVER_SCRIPT],
    )
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            t0 = time.perf_counter()
            for i in range(n_calls):
                sp = SPECIES_CYCLE[i % len(SPECIES_CYCLE)]
                res = await session.call_tool("species_stats", arguments={"species": sp})
                assert not res.isError
            total_sec = time.perf_counter() - t0

    avg_ms = (total_sec / n_calls) * 1000.0
    return total_sec, avg_ms


async def time_http(n_calls: int = NUM_CALLS) -> tuple[float, float]:
    if not check_port_open("127.0.0.1", 8000):
        raise ConnectionError(
            "HTTP MCP server is not running on 127.0.0.1:8000.\n"
            "Start it in a separate terminal first:\n"
            "  python s16_penguin_mcp/penguin_server.py --transport http"
        )

    # Prefer Streamable HTTP (/mcp), fall back to SSE (/sse) if needed
    try:
        from mcp.client.streamable_http import streamablehttp_client

        async with streamablehttp_client(HTTP_URL) as (read_stream, write_stream, _):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                t0 = time.perf_counter()
                for i in range(n_calls):
                    sp = SPECIES_CYCLE[i % len(SPECIES_CYCLE)]
                    res = await session.call_tool("species_stats", arguments={"species": sp})
                    assert not res.isError
                total_sec = time.perf_counter() - t0
    except Exception:
        from mcp.client.sse import sse_client

        async with sse_client(SSE_URL) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                t0 = time.perf_counter()
                for i in range(n_calls):
                    sp = SPECIES_CYCLE[i % len(SPECIES_CYCLE)]
                    res = await session.call_tool("species_stats", arguments={"species": sp})
                    assert not res.isError
                total_sec = time.perf_counter() - t0

    avg_ms = (total_sec / n_calls) * 1000.0
    return total_sec, avg_ms


async def main():
    print(f"Benchmarking {NUM_CALLS} calls to species_stats across plain Python, stdio, and HTTP...\n")

    py_sec, py_ms = time_plain_python(NUM_CALLS)
    print(f"[1/3] plain_python : total={py_sec:.6f}s | avg={py_ms:.3f} ms/call")

    stdio_sec, stdio_ms = await time_stdio(NUM_CALLS)
    print(f"[2/3] stdio        : total={stdio_sec:.6f}s | avg={stdio_ms:.3f} ms/call")

    http_sec, http_ms = await time_http(NUM_CALLS)
    print(f"[3/3] http         : total={http_sec:.6f}s | avg={http_ms:.3f} ms/call")

    rows = [
        {
            "transport": "plain_python",
            "calls": NUM_CALLS,
            "total_seconds": round(py_sec, 6),
            "avg_ms": round(py_ms, 3),
        },
        {
            "transport": "stdio",
            "calls": NUM_CALLS,
            "total_seconds": round(stdio_sec, 6),
            "avg_ms": round(stdio_ms, 3),
        },
        {
            "transport": "http",
            "calls": NUM_CALLS,
            "total_seconds": round(http_sec, 6),
            "avg_ms": round(http_ms, 3),
        },
    ]

    with open(TIMING_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["transport", "calls", "total_seconds", "avg_ms"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved benchmark results to {TIMING_CSV}")


if __name__ == "__main__":
    asyncio.run(main())
