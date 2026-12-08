import csv
import os
import random

random.seed(42)

SOCIETY_NAME = "Greenwood Heights Society"

TEMPLATES = [
    # water leak -> call_plumber
    ("water leak", "call_plumber", [
        "There is a continuous water leak under the kitchen sink in flat {flat}.",
        "Bathroom tap is leaking badly in {flat}, please send someone urgently.",
        "Water is dripping from the ceiling pipe in flat {flat}.",
        "Main bathroom pipe burst in {flat}, floor is completely wet.",
        "Overhead tank overflow causing leakage near flat {flat}."
    ]),
    # lift stuck -> call_electrician
    ("lift stuck", "call_electrician", [
        "Lift is stuck on the 4th floor near flat {flat}, please help immediately.",
        "The elevator stopped working and doors are jammed near {flat}.",
        "B-wing lift is not responding when pressed from flat {flat}.",
        "Someone is stuck inside the elevator, reported by flat {flat}.",
        "Lift buttons and display are completely dead on {flat} floor."
    ]),
    # power cut -> call_electrician
    ("power cut", "call_electrician", [
        "Sudden power cut in flat {flat} while other flats have electricity.",
        "No electricity in {flat} since morning, MCB keeps tripping.",
        "Voltage fluctuation and power failure reported in flat {flat}.",
        "Corridor lights and power backup are off outside flat {flat}.",
        "Frequent power cuts happening in {flat} wing today."
    ]),
    # parking dispute -> notify_secretary
    ("parking dispute", "notify_secretary", [
        "Someone parked their car in the allotted slot of flat {flat}.",
        "Parking dispute in basement: a visitor vehicle is blocking flat {flat}'s car.",
        "Two-wheeler parked illegally in front of {flat} parking spot again.",
        "Neighbor from another wing is using flat {flat}'s reserved parking space.",
        "Urgent parking issue near Gate 2, complaint raised by flat {flat}."
    ]),
    # noise -> notify_secretary
    ("noise", "notify_secretary", [
        "Loud music and party noise coming from upstairs, disturbing flat {flat}.",
        "Excessive drilling and renovation noise late at night near {flat}.",
        "Children shouting and making too much noise in the corridor outside flat {flat}.",
        "Barking and loud disturbance reported by residents of flat {flat}.",
        "Heavy furniture dragging noise past 11 PM above flat {flat}."
    ]),
    # garbage -> create_ticket
    ("garbage", "create_ticket", [
        "Garbage has not been collected from outside flat {flat} for two days.",
        "Dustbin near the staircase of {flat} is overflowing with waste.",
        "Bad smell due to uncleaned trash bags left near flat {flat}.",
        "Housekeeping missed garbage pickup on {flat}'s floor this morning.",
        "Dry and wet waste dumped in the common passage near flat {flat}."
    ]),
]

WINGS = ["A", "B", "C", "D"]


def generate_complaints(num_messages=40):
    rows = []
    for i in range(1, num_messages + 1):
        msg_id = f"MSG{i:03d}"
        wing = random.choice(WINGS)
        floor = random.randint(1, 8)
        unit = random.randint(1, 4)
        flat_no = f"{wing}-{floor}0{unit}"

        category, expected_action, templates = random.choice(TEMPLATES)
        template = random.choice(templates)
        message = f"[{SOCIETY_NAME}] {template.format(flat=flat_no)}"

        rows.append({
            "msg_id": msg_id,
            "flat_no": flat_no,
            "message": message,
            "expected_action": expected_action,
        })
    return rows


def main():
    os.makedirs("s02_complaint_desk", exist_ok=True)
    # Save in current folder if already inside s02_complaint_desk, else inside s02_complaint_desk/
    if os.path.basename(os.getcwd()) == "s02_complaint_desk":
        out_path = "society_complaints.csv"
    else:
        out_path = os.path.join("s02_complaint_desk", "society_complaints.csv")

    rows = generate_complaints(40)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["msg_id", "flat_no", "message", "expected_action"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated {len(rows)} complaints at {out_path}")


if __name__ == "__main__":
    main()
