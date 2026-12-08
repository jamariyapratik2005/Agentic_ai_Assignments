import csv
import json
import mimetypes
import os
import subprocess
import sys
import time
from datetime import datetime
import requests
from google import genai
from google.genai import types

from generate_voice_notes import generate_spoken_wavs

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPENSES_CSV = os.path.join(BASE_DIR, "expenses.csv")
SHEET_CSV = os.path.join(BASE_DIR, "sheet_rows.csv")
MOCK_ZAP_SCRIPT = os.path.join(BASE_DIR, "mock_zap.py")

WEBHOOK_URL = os.environ.get("MOCK_ZAP_URL", "http://127.0.0.1:5000/hooks/catch/expense")
HEALTH_URL = "http://127.0.0.1:5000/health"
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

EXPENSE_FIELDS = ["timestamp", "source", "shop", "total_inr", "category", "input_ref"]


def get_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable not set. "
            "Run: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
        )
    return genai.Client(api_key=api_key)


def ensure_mock_zap_running():
    """Start mock_zap.py in background if port 5000 is not already listening."""
    try:
        r = requests.get(HEALTH_URL, timeout=1.5)
        if r.status_code == 200:
            return None
    except Exception:
        pass

    proc = subprocess.Popen(
        [sys.executable, MOCK_ZAP_SCRIPT],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(25):
        try:
            r = requests.get(HEALTH_URL, timeout=1.0)
            if r.status_code == 200:
                return proc
        except Exception:
            time.sleep(0.3)
    return proc


# --- Tool 1: add_expense ---
def add_expense(shop: str, total_inr: float, category: str, source: str, input_ref: str = "") -> dict:
    """Append an extracted expense row to expenses.csv with source set to image, audio, or text."""
    file_exists = os.path.exists(EXPENSES_CSV)
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "shop": str(shop).strip() or "Unknown",
        "total_inr": int(round(float(total_inr))),
        "category": str(category).strip().lower() or "other",
        "input_ref": input_ref,
    }
    with open(EXPENSES_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EXPENSE_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    return {"status": "saved_to_expenses_csv", "expense": row}


# --- Tool 2: send_to_automation ---
def send_to_automation(shop: str, total_inr: float, category: str, source: str) -> dict:
    """Post the expense JSON to the local mock Zapier webhook (/hooks/catch/expense)."""
    payload = {
        "shop": str(shop).strip() or "Unknown",
        "total_inr": int(round(float(total_inr))),
        "category": str(category).strip().lower() or "other",
        "source": source,
    }
    resp = requests.post(WEBHOOK_URL, json=payload, timeout=10)
    resp.raise_for_status()
    return {"status": "posted_to_webhook", "http_status": resp.status_code, "webhook_response": resp.json()}


def extract_expense_from_input(client, input_type: str, value: str) -> dict:
    """
    Send image bytes, audio bytes, or typed text to Gemini API at temperature=0
    and return structured JSON: {"shop": str, "total_inr": int, "category": str}.
    """
    instruction = (
        "Extract the expense details from this input. "
        "Return ONLY valid JSON with exact keys: "
        '{"shop": "<merchant or shop name, or Auto/Transport if none>", '
        '"total_inr": <integer total amount in INR>, '
        '"category": "<one of: groceries, transport, food, medical, shopping, utilities, other>"}.'
    )

    if input_type == "image":
        mime_type = mimetypes.guess_type(value)[0] or "image/jpeg"
        with open(value, "rb") as f:
            img_bytes = f.read()
        contents = [
            types.Part.from_bytes(data=img_bytes, mime_type=mime_type),
            instruction,
        ]
    elif input_type == "audio":
        mime_type = mimetypes.guess_type(value)[0] or "audio/wav"
        with open(value, "rb") as f:
            audio_bytes = f.read()
        contents = [
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
            instruction,
        ]
    elif input_type == "text":
        contents = f"{instruction}\n\nExpense text: {value}"
    else:
        raise ValueError(f"Unsupported input_type: {input_type}")

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
        ),
    )
    time.sleep(2.5)

    parsed = json.loads((response.text or "{}").strip())
    return {
        "shop": str(parsed.get("shop", "Unknown")).strip(),
        "total_inr": int(round(float(parsed.get("total_inr", 0)))),
        "category": str(parsed.get("category", "other")).strip().lower(),
    }


def process_expense(client, input_type: str, value: str, forward_to_webhook: bool = True) -> dict:
    """
    Full multimodal agent pipeline for one expense:
      1. Extract JSON (shop, total_inr, category) via Gemini at temperature=0
      2. Call add_expense tool (appends to expenses.csv with source)
      3. Optionally call send_to_automation tool (posts to mock_zap.py -> sheet_rows.csv)
    """
    extracted = extract_expense_from_input(client, input_type, value)
    tool_calls = []

    ref = os.path.basename(value) if input_type in {"image", "audio"} else value
    res1 = add_expense(
        shop=extracted["shop"],
        total_inr=extracted["total_inr"],
        category=extracted["category"],
        source=input_type,
        input_ref=ref,
    )
    tool_calls.append({"tool": "add_expense", "args": {**extracted, "source": input_type}, "result": res1})

    if forward_to_webhook:
        res2 = send_to_automation(
            shop=extracted["shop"],
            total_inr=extracted["total_inr"],
            category=extracted["category"],
            source=input_type,
        )
        tool_calls.append({"tool": "send_to_automation", "args": {**extracted, "source": input_type}, "result": res2})

    return {
        "input_type": input_type,
        "input_value": ref,
        "extracted": extracted,
        "tool_calls": tool_calls,
    }


def main():
    # Ensure spoken voice notes exist on Windows if placeholders are present
    generate_spoken_wavs()

    # Reset CSVs for a clean run
    for p in [EXPENSES_CSV, SHEET_CSV]:
        if os.path.exists(p):
            os.remove(p)

    zap_proc = ensure_mock_zap_running()
    try:
        client = get_client()

        # 3 images + 3 voice notes + 1 typed text = 7 rows in expenses.csv, and 6 forwarded to sheet_rows.csv
        inputs = [
            ("image", os.path.join(BASE_DIR, "bill_01.jpg"), True),
            ("image", os.path.join(BASE_DIR, "bill_02.jpg"), True),
            ("image", os.path.join(BASE_DIR, "bill_03.jpg"), True),
            ("audio", os.path.join(BASE_DIR, "voice_01.wav"), True),
            ("audio", os.path.join(BASE_DIR, "voice_02.wav"), True),
            ("audio", os.path.join(BASE_DIR, "voice_03.wav"), True),
            ("text", "Paid 340 rupees for dinner at Honest Restaurant", False),
        ]

        for idx, (itype, val, send_hook) in enumerate(inputs, start=1):
            out = process_expense(client, itype, val, forward_to_webhook=send_hook)
            print(f"[{idx}/{len(inputs)}] ({itype}) -> {out['extracted']} | webhook={send_hook}")

        with open(EXPENSES_CSV, "r", encoding="utf-8") as f:
            exp_rows = list(csv.DictReader(f))
        with open(SHEET_CSV, "r", encoding="utf-8") as f:
            sheet_rows = list(csv.DictReader(f))

        print(f"\nConfirmed {len(exp_rows)} rows in {EXPENSES_CSV}")
        print(f"Confirmed {len(sheet_rows)} rows in {SHEET_CSV}")
        assert len(exp_rows) >= 6, "Expected at least 6 rows in expenses.csv"
        assert len(sheet_rows) == 6, f"Expected 6 rows in sheet_rows.csv, got {len(sheet_rows)}"
    finally:
        if zap_proc is not None:
            zap_proc.terminate()
            zap_proc.wait(timeout=5)


if __name__ == "__main__":
    main()
