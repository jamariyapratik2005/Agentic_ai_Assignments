import os
import re
from enum import Enum

from dispute_tools import find_last_failed, get_refund_status, calc_refund_amount

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_TRACE_TXT = os.path.join(BASE_DIR, "state_trace.txt")


class State(Enum):
    PLAN = "PLAN"
    CALL_TOOL = "CALL_TOOL"
    OBSERVE = "OBSERVE"
    ANSWER = "ANSWER"
    STOP = "STOP"


# Explicit state transition table
TRANSITIONS = {
    State.PLAN: {
        "has_step": State.CALL_TOOL,
        "done": State.ANSWER,
        "halt": State.STOP,
    },
    State.CALL_TOOL: {
        "tool_ok": State.OBSERVE,
        "halt": State.STOP,
    },
    State.OBSERVE: {
        "next_step": State.PLAN,
        "done": State.ANSWER,
        "halt": State.STOP,
    },
    State.ANSWER: {
        "finish": State.STOP,
    },
    State.STOP: {},
}

TOOLS = {
    "find_last_failed": find_last_failed,
    "get_refund_status": get_refund_status,
    "calc_refund_amount": calc_refund_amount,
}


def extract_payer_id(question: str) -> str:
    match = re.search(r"\bP\d{4}\b", question.upper())
    return match.group(0) if match else "P0007"


def scripted_planner(payer_id: str) -> list[dict]:
    """Fixed 3-hop plan: find_last_failed -> get_refund_status -> calc_refund_amount."""
    return [
        {"tool": "find_last_failed", "arg_key": "payer_id", "arg_value": payer_id},
        {"tool": "get_refund_status", "arg_key": "txn_id", "arg_from": "last_txn_id"},
        {"tool": "calc_refund_amount", "arg_key": "txn_id", "arg_from": "last_txn_id"},
    ]


def run_scripted_agent(question: str, trace_path: str | None = STATE_TRACE_TXT) -> dict:
    """Run the state machine on a multi-hop UPI refund question."""
    payer_id = extract_payer_id(question)
    plan = scripted_planner(payer_id)

    state = State.PLAN
    step_idx = 0
    context = {"payer_id": payer_id, "observations": []}
    trace_lines = [f"Question: {question}", f"Initial State: {state.value}"]

    def transition(event: str, detail: str = "") -> State:
        nonlocal state
        next_state = TRANSITIONS[state][event]
        msg = f"{state.value} --({event})--> {next_state.value}"
        if detail:
            msg += f" | {detail}"
        trace_lines.append(msg)
        state = next_state
        return state

    current_call = None
    last_result = None
    final_answer = ""
    steps_taken = 0

    while state != State.STOP:
        if state == State.PLAN:
            if step_idx < len(plan):
                spec = plan[step_idx]
                arg_val = (
                    spec["arg_value"]
                    if "arg_value" in spec
                    else context.get(spec["arg_from"], "")
                )
                current_call = (spec["tool"], arg_val)
                transition("has_step", f"Hop {step_idx + 1}: {spec['tool']}({arg_val})")
            else:
                transition("done", "All planned hops completed")

        elif state == State.CALL_TOOL:
            tool_name, arg_val = current_call
            steps_taken += 1
            last_result = TOOLS[tool_name](arg_val)
            transition("tool_ok", f"Executed {tool_name}({arg_val})")

        elif state == State.OBSERVE:
            context["observations"].append({"call": current_call, "result": last_result})
            if isinstance(last_result, dict) and "txn_id" in last_result:
                context["last_txn_id"] = last_result["txn_id"]
            if isinstance(last_result, dict) and "refund_status" in last_result:
                context["refund_status"] = last_result["refund_status"]
            if isinstance(last_result, dict) and "refund_amount_inr" in last_result:
                context["refund_amount_inr"] = last_result["refund_amount_inr"]

            step_idx += 1
            if step_idx < len(plan):
                transition("next_step", f"Observed: {last_result}")
            else:
                transition("done", f"Observed final hop: {last_result}")

        elif state == State.ANSWER:
            txn_id = context.get("last_txn_id", "N/A")
            ref_status = context.get("refund_status", "UNKNOWN")
            ref_amt = context.get("refund_amount_inr", 0)
            final_answer = (
                f"Payer {payer_id}'s last failed payment is {txn_id}. "
                f"Its refund status is {ref_status} for INR {ref_amt}."
            )
            transition("finish", f"Answer: {final_answer}")

    trace_text = "\n".join(trace_lines) + "\n"
    if trace_path:
        with open(trace_path, "w", encoding="utf-8") as f:
            f.write(trace_text)

    return {
        "question": question,
        "steps_taken": steps_taken,
        "llm_calls": 0,
        "final_answer": final_answer,
        "trace": trace_text,
    }


if __name__ == "__main__":
    q = "Where is the refund of payer P0007's last failed payment?"
    result = run_scripted_agent(q, trace_path=STATE_TRACE_TXT)
    print(result["trace"])
    print(f"Saved state trace to {STATE_TRACE_TXT}")
