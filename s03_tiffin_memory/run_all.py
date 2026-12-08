import os
import subprocess
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AGENT_SCRIPT = os.path.join(BASE_DIR, "tiffin_agent.py")
LONG_TERM_LOG = os.path.join(BASE_DIR, "long_term_runs.txt")
MEMORY_FILE = os.path.join(BASE_DIR, "customer_memory.json")


def run_cmd(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("ERROR:", result.stderr)
        sys.exit(result.returncode)
    return result.stdout.strip()


def main():
    # Clean old memory so runs 1 -> 2 -> 3 are fresh
    if os.path.exists(MEMORY_FILE):
        os.remove(MEMORY_FILE)

    print("1/3: Running 7-message short-term memory chat...")
    print(run_cmd([sys.executable, AGENT_SCRIPT, "--run-short-term"]))

    print("\n2/3: Running 3 separate long-term memory runs for --customer meera...")
    meera_messages = [
        "Hi, I want a veg tiffin with mild spice please.",
        "Please note I am allergic to peanuts and dairy.",
        "Send my usual lunch tiffin today!",
    ]

    with open(LONG_TERM_LOG, "w", encoding="utf-8") as f:
        for i, msg in enumerate(meera_messages, start=1):
            out = run_cmd([sys.executable, AGENT_SCRIPT, "--customer", "meera", "--message", msg])
            f.write(f"=== Run {i} ===\n{out}\n\n")
            print(f"[Long-Term Run {i}/3] Done")
            time.sleep(4)
    print(f"Saved long-term runs to {LONG_TERM_LOG}")

    print("\n3/3: Running 5-query contextual memory comparison...")
    print(run_cmd([sys.executable, AGENT_SCRIPT, "--run-context-test"]))

    print("\nAll tasks complete! Ready to commit s03_tiffin_memory to GitHub.")


if __name__ == "__main__":
    main()
