import csv
import os
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV = os.path.join(BASE_DIR, "society_complaints.csv")
TICKETS_CSV = os.path.join(BASE_DIR, "tickets.csv")


def perceive(message: str) -> dict:
    """Extract flat_no, category, and urgency using keyword rules."""
    msg_lower = message.lower()

    # Extract flat number like A-101, B-402
    flat_match = re.search(r"\b[A-D]-\d{3}\b", message)
    flat_no = flat_match.group(0) if flat_match else "UNKNOWN"

    # Category keyword rules
    if any(k in msg_lower for k in ["water", "leak", "leakage", "tap", "pipe", "dripping"]):
        category = "water_leak"
    elif any(k in msg_lower for k in ["lift", "elevator"]):
        category = "lift_stuck"
    elif any(k in msg_lower for k in ["power", "electricity", "mcb", "voltage"]):
        category = "power_cut"
    elif any(k in msg_lower for k in ["parking", "parked", "vehicle", "car", "two-wheeler"]):
        category = "parking_dispute"
    elif any(k in msg_lower for k in ["noise", "loud", "music", "drilling", "shouting", "disturbance"]):
        category = "noise"
    elif any(k in msg_lower for k in ["garbage", "dustbin", "trash", "waste"]):
        category = "garbage"
    else:
        category = "other"

    # Urgency keyword rules
    if any(k in msg_lower for k in ["stuck", "burst", "urgently", "urgent", "immediately", "dead", "no electricity"]):
        urgency = "high"
    elif any(k in msg_lower for k in ["leaking", "power cut", "blocking", "late at night", "overflowing"]):
        urgency = "medium"
    else:
        urgency = "low"

    return {
        "flat_no": flat_no,
        "category": category,
        "urgency": urgency,
        "raw_message": message,
    }


def think(state: dict) -> tuple[str, str]:
    """Decide action and reason based on perceived state."""
    category = state["category"]

    if category == "water_leak":
        return "call_plumber", "Plumbing/water leakage issue requires a plumber."
    elif category in ("lift_stuck", "power_cut"):
        return "call_electrician", f"Electrical or lift issue ({category}) requires an electrician."
    elif category in ("parking_dispute", "noise"):
        return "notify_secretary", f"Resident dispute ({category}) should be handled by the society secretary."
    else:
        return "create_ticket", f"General maintenance/housekeeping issue ({category}) logged as a ticket."


def act(action: str, state: dict, msg_id: str = "", reason: str = "", tickets_path: str = TICKETS_CSV) -> None:
    """Append a processed complaint row to tickets.csv."""
    file_exists = os.path.exists(tickets_path)
    with open(tickets_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["msg_id", "flat_no", "category", "urgency", "action", "reason"]
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "msg_id": msg_id,
            "flat_no": state["flat_no"],
            "category": state["category"],
            "urgency": state["urgency"],
            "action": action,
            "reason": reason,
        })


def run_rule_agent(input_csv: str = INPUT_CSV, tickets_csv: str = TICKETS_CSV) -> tuple[int, int]:
    """Run perceive -> think -> act loop over all messages and return (matches, total)."""
    if os.path.exists(tickets_csv):
        os.remove(tickets_csv)

    matches = 0
    total = 0

    with open(input_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += 1
            state = perceive(row["message"])
            action, reason = think(state)
            act(action, state, msg_id=row["msg_id"], reason=reason, tickets_path=tickets_csv)

            if action == row["expected_action"]:
                matches += 1

    return matches, total


if __name__ == "__main__":
    matches, total = run_rule_agent()
    print(f"Rule-based Agent: {matches}/{total} actions matched expected_action.")
