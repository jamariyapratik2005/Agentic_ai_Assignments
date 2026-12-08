import json
import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(BASE_DIR, "penguin_server.py")
TRANSCRIPT_TXT = os.path.join(BASE_DIR, "jsonrpc_transcript.txt")


def main():
    proc = subprocess.Popen(
        [sys.executable, SERVER_SCRIPT],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )

    transcript_lines = []

    def send_jsonrpc(payload: dict) -> str:
        # One JSON object per line on stdio
        line = json.dumps(payload, separators=(",", ":"))
        proc.stdin.write(line + "\n")
        proc.stdin.flush()
        transcript_lines.append(f">>> REQUEST:  {line}")
        print(f">>> REQUEST:  {line}")
        return line

    def read_response(expected_id: int) -> dict:
        while True:
            raw_line = proc.stdout.readline()
            if not raw_line:
                err = proc.stderr.read()
                raise RuntimeError(f"Server closed stdout unexpectedly. stderr:\n{err}")
            stripped = raw_line.strip()
            if not stripped:
                continue
            transcript_lines.append(f"<<< RESPONSE: {stripped}")
            print(f"<<< RESPONSE: {stripped}")
            parsed = json.loads(stripped)
            if parsed.get("id") == expected_id:
                return parsed

    try:
        # 1. initialize (request with id=1)
        send_jsonrpc({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {
                    "name": "raw-jsonrpc-client",
                    "version": "1.0.0",
                },
            },
        })
        read_response(expected_id=1)

        # 2. notifications/initialized (notification has NO 'id' and expects no response)
        send_jsonrpc({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        })

        # 3. tools/list (request with id=2)
        send_jsonrpc({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {},
        })
        read_response(expected_id=2)

        # 4. tools/call for species_stats with 'Gentoo' (request with id=3)
        send_jsonrpc({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "species_stats",
                "arguments": {"species": "Gentoo"},
            },
        })
        read_response(expected_id=3)

    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    with open(TRANSCRIPT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(transcript_lines) + "\n")

    print(f"\nSaved raw JSON-RPC transcript to {TRANSCRIPT_TXT}")


if __name__ == "__main__":
    main()
