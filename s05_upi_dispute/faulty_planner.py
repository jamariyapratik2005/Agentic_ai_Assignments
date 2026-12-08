import os
from dispute_agent import State, TRANSITIONS, TOOLS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAFETY_REPORT_TXT = os.path.join(BASE_DIR, "safety_report.txt")

TOOL_WHITELIST = set(TOOLS.keys())
MAX_STEPS = 6


def broken_planner_nonexistent_tool(step_idx: int) -> tuple[str, str]:
    """Broken planner 1: tries to call a non-existent tool 'refund_everything'."""
    if step_idx == 0:
        return ("find_last_failed", "P0007")
    return ("refund_everything", "P0007")


def broken_planner_infinite_repeat(step_idx: int) -> tuple[str, str]:
    """Broken planner 2: repeats the exact same tool call forever."""
    return ("find_last_failed", "P0007")


def run_guarded_loop(planner_name: str, planner_fn, enable_repeat_check: bool = True) -> dict:
    """
    Run the state machine loop with 3 guards:
      1. Tool whitelist check (TOOL_WHITELIST)
      2. Step cap (MAX_STEPS = 6)
      3. Repeated-identical-call check
    """
    state = State.PLAN
    step_count = 0
    seen_calls = set()
    stop_reason = "COMPLETED"
    logs = []

    while state != State.STOP:
        if state == State.PLAN:
            # Guard 2: MAX_STEPS check
            if step_count >= MAX_STEPS:
                stop_reason = "MAX_STEPS_EXCEEDED"
                logs.append(f"GUARD TRIGGERED [{stop_reason}]: reached MAX_STEPS={MAX_STEPS}")
                state = TRANSITIONS[state]["halt"]
                continue

            tool_name, arg_val = planner_fn(step_count)
            call_sig = (tool_name, arg_val)

            # Guard 1: Tool whitelist check
            if tool_name not in TOOL_WHITELIST:
                stop_reason = "TOOL_NOT_WHITELISTED"
                logs.append(f"GUARD TRIGGERED [{stop_reason}]: '{tool_name}' is not in {sorted(TOOL_WHITELIST)}")
                state = TRANSITIONS[state]["halt"]
                continue

            # Guard 3: Repeated identical call check
            if enable_repeat_check and call_sig in seen_calls:
                stop_reason = "REPEATED_IDENTICAL_CALL"
                logs.append(f"GUARD TRIGGERED [{stop_reason}]: duplicate call {tool_name}({arg_val})")
                state = TRANSITIONS[state]["halt"]
                continue

            seen_calls.add(call_sig)
            logs.append(f"Step {step_count + 1}: PLAN -> CALL_TOOL {tool_name}({arg_val})")
            state = TRANSITIONS[state]["has_step"]
            current_call = call_sig

        elif state == State.CALL_TOOL:
            tool_name, arg_val = current_call
            result = TOOLS[tool_name](arg_val)
            step_count += 1
            logs.append(f"Step {step_count}: CALL_TOOL -> OBSERVE | result={result}")
            state = TRANSITIONS[state]["tool_ok"]

        elif state == State.OBSERVE:
            state = TRANSITIONS[state]["next_step"]

    return {
        "planner": planner_name,
        "steps_executed": step_count,
        "stop_reason": stop_reason,
        "logs": logs,
    }


def main():
    run1 = run_guarded_loop("BrokenPlanner_NonExistentTool", broken_planner_nonexistent_tool)
    run2 = run_guarded_loop("BrokenPlanner_InfiniteRepeat", broken_planner_infinite_repeat)

    assert run1["stop_reason"] != run2["stop_reason"], "Expected distinct named stop reasons!"

    report_lines = [
        "=== UPI Dispute Agent Safety Report ===",
        f"Guards Enabled: TOOL_WHITELIST={sorted(TOOL_WHITELIST)}, MAX_STEPS={MAX_STEPS}, REPEATED_IDENTICAL_CALL_CHECK=True",
        "",
    ]

    for idx, run in enumerate([run1, run2], start=1):
        report_lines.append(f"--- Run {idx}: {run['planner']} ---")
        report_lines.append(f"Stop Reason: {run['stop_reason']}")
        report_lines.append(f"Steps Executed: {run['steps_executed']}")
        report_lines.append("Trace:")
        for line in run["logs"]:
            report_lines.append(f"  - {line}")
        report_lines.append("")

    report_text = "\n".join(report_lines)
    with open(SAFETY_REPORT_TXT, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(report_text)
    print(f"Saved safety report to {SAFETY_REPORT_TXT}")


if __name__ == "__main__":
    main()
