import csv
import json
import os
import sqlite3
import urllib.parse
import urllib.request
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MARKS_CSV = os.path.join(BASE_DIR, "coaching_marks.csv")
FEES_DB = os.path.join(BASE_DIR, "coaching.db")


def generate_coaching_data() -> None:
    """Generate coaching_marks.csv (60 students, 4 subjects, 0-100) and coaching.db (fees table)."""
    np.random.seed(42)

    subjects = ["maths", "physics", "chemistry", "english"]
    batches = ["A", "B"]

    rows = []
    fee_rows = []
    for i in range(1, 61):
        student_id = f"STU{i:03d}"
        name = f"Student_{i:02d}"
        batch = batches[0] if i <= 30 else batches[1]

        # Generate marks 0 to 100
        marks = np.random.randint(0, 101, size=4)
        avg_marks = round(float(np.mean(marks)), 2)

        rows.append({
            "student_id": student_id,
            "name": name,
            "batch": batch,
            "maths": int(marks[0]),
            "physics": int(marks[1]),
            "chemistry": int(marks[2]),
            "english": int(marks[3]),
            "average": avg_marks,
        })

        # Fees status: ~30% overdue
        status = "overdue" if np.random.rand() < 0.30 else "paid"
        amount_due = int(np.random.choice([2500, 5000, 7500])) if status == "overdue" else 0
        fee_rows.append((student_id, name, batch, status, amount_due))

    with open(MARKS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["student_id", "name", "batch", "maths", "physics", "chemistry", "english", "average"],
        )
        writer.writeheader()
        writer.writerows(rows)

    conn = sqlite3.connect(FEES_DB)
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS fees")
    cur.execute(
        """
        CREATE TABLE fees (
            student_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            batch TEXT NOT NULL,
            fee_status TEXT NOT NULL,
            amount_due INTEGER NOT NULL
        )
        """
    )
    cur.executemany(
        "INSERT INTO fees (student_id, name, batch, fee_status, amount_due) VALUES (?, ?, ?, ?, ?)",
        fee_rows,
    )
    conn.commit()
    conn.close()


def read_marks_csv(student_id: str) -> dict:
    """Read marks for a given student_id from coaching_marks.csv."""
    if not os.path.exists(MARKS_CSV):
        generate_coaching_data()

    with open(MARKS_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["student_id"].upper() == student_id.upper():
                return {
                    "student_id": row["student_id"],
                    "name": row["name"],
                    "batch": row["batch"],
                    "maths": int(row["maths"]),
                    "physics": int(row["physics"]),
                    "chemistry": int(row["chemistry"]),
                    "english": int(row["english"]),
                    "average": float(row["average"]),
                }
    return {"student_id": student_id, "error": "Student not found in coaching_marks.csv"}


def query_fees_db(student_id: str) -> dict:
    """Run a parameterised SQL query on the fees table in coaching.db."""
    if not os.path.exists(FEES_DB):
        generate_coaching_data()

    conn = sqlite3.connect(FEES_DB)
    cur = conn.cursor()
    cur.execute(
        "SELECT student_id, name, batch, fee_status, amount_due FROM fees WHERE student_id = ?",
        (student_id.upper(),),
    )
    row = cur.fetchone()
    conn.close()

    if row:
        return {
            "student_id": row[0],
            "name": row[1],
            "batch": row[2],
            "fee_status": row[3],
            "amount_due": row[4],
        }
    return {"student_id": student_id, "error": "Student not found in coaching.db"}


def get_batch_student_ids(batch: str = "A") -> list[str]:
    """Helper to list all student_ids in a given batch."""
    if not os.path.exists(MARKS_CSV):
        generate_coaching_data()
    ids = []
    with open(MARKS_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["batch"].upper() == batch.upper():
                ids.append(row["student_id"])
    return ids


def get_rain_forecast(city: str) -> dict:
    """Call Open-Meteo geocoding + forecast API for the next 6 hours' rain chance."""
    try:
        geo_url = (
            "https://geocoding-api.open-meteo.com/v1/search?"
            + urllib.parse.urlencode({"name": city, "count": 1, "language": "en", "format": "json"})
        )
        with urllib.request.urlopen(geo_url, timeout=10) as resp:
            geo_data = json.loads(resp.read().decode("utf-8"))

        results = geo_data.get("results")
        if not results:
            return {"city": city, "error": "City not found on Open-Meteo"}

        lat = results[0]["latitude"]
        lon = results[0]["longitude"]
        resolved_name = results[0].get("name", city)

        weather_url = (
            "https://api.open-meteo.com/v1/forecast?"
            + urllib.parse.urlencode({
                "latitude": lat,
                "longitude": lon,
                "hourly": "precipitation_probability",
                "forecast_hours": 6,
                "timezone": "auto",
            })
        )
        with urllib.request.urlopen(weather_url, timeout=10) as resp:
            w_data = json.loads(resp.read().decode("utf-8"))

        hourly = w_data.get("hourly", {})
        times = hourly.get("time", [])[:6]
        probs = hourly.get("precipitation_probability", [])[:6]

        return {
            "city": resolved_name,
            "latitude": lat,
            "longitude": lon,
            "next_6_hours": [
                {"time": t, "rain_chance_pct": p} for t, p in zip(times, probs)
            ],
            "max_rain_chance_pct": max(probs) if probs else 0,
        }
    except Exception as exc:
        return {"city": city, "error": f"Open-Meteo request failed: {exc}"}


if __name__ == "__main__":
    generate_coaching_data()
    print("Generated coaching_marks.csv and coaching.db.")

    test_ids = ["STU001", "STU010", "STU025"]
    for sid in test_ids:
        print(f"\n--- Testing {sid} ---")
        print("Marks:", read_marks_csv(sid))
        print("Fees: ", query_fees_db(sid))

    print("\n--- Testing Weather ---")
    print("Rain Forecast (Ahmedabad):", get_rain_forecast("Ahmedabad"))
