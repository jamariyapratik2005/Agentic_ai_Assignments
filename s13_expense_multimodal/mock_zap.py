import csv
import os
from datetime import datetime
from flask import Flask, jsonify, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SHEET_CSV = os.path.join(BASE_DIR, "sheet_rows.csv")
FIELDNAMES = ["received_at", "source", "shop", "total_inr", "category"]

app = Flask(__name__)


def _ensure_csv():
    if not os.path.exists(SHEET_CSV):
        with open(SHEET_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/hooks/catch/expense", methods=["POST"])
def catch_expense():
    data = request.get_json(force=True, silent=True) or {}
    _ensure_csv()

    row = {
        "received_at": datetime.now().isoformat(timespec="seconds"),
        "source": data.get("source", "unknown"),
        "shop": data.get("shop", "Unknown"),
        "total_inr": data.get("total_inr", 0),
        "category": data.get("category", "other"),
    }

    with open(SHEET_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writerow(row)

    return jsonify({"status": "accepted", "row": row}), 200


if __name__ == "__main__":
    _ensure_csv()
    print(f"Starting local Mock Zapier webhook on http://127.0.0.1:5000/hooks/catch/expense")
    print(f"Appending rows to: {SHEET_CSV}")
    app.run(host="127.0.0.1", port=5000, debug=False)
