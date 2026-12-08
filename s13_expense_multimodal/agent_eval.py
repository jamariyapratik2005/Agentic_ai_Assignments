import csv
import json
import os
import requests

from generate_voice_notes import generate_spoken_wavs
from expense_agent import (
    BASE_DIR,
    EXPENSES_CSV,
    SHEET_CSV,
    get_client,
    ensure_mock_zap_running,
    process_expense,
)

EVAL_CASES_CSV = os.path.join(BASE_DIR, "eval_cases.csv")
TRACES_JSONL = os.path.join(BASE_DIR, "traces.jsonl")
EVAL_SUMMARY_CSV = os.path.join(BASE_DIR, "eval_summary.csv")


def write_eval_cases_csv() -> list[dict]:
    """Create eval_cases.csv with 10 test cases (3 images, 3 voice notes, 4 typed lines)."""
    cases = [
        {"case_id": "CASE01", "input_type": "image", "input_value": "bill_01.jpg", "expected_total_inr": 535},
        {"case_id": "CASE02", "input_type": "image", "input_value": "bill_02.jpg", "expected_total_inr": 535},
        {"case_id": "CASE03", "input_type": "image", "input_value": "bill_03.jpg", "expected_total_inr": 535},
        {"case_id": "CASE04", "input_type": "audio", "input_value": "voice_01.wav", "expected_total_inr": 120},
        {"case_id": "CASE05", "input_type": "audio", "input_value": "voice_02.wav", "expected_total_inr": 250},
        {"case_id": "CASE06", "input_type": "audio", "input_value": "voice_03.wav", "expected_total_inr": 410},
        {"case_id": "CASE07", "input_type": "text", "input_value": "Spent 120 rupees on auto yesterday", "expected_total_inr": 120},
        {"case_id": "CASE08", "input_type": "text", "input_value": "Paid 650 rupees at D-Mart for household groceries", "expected_total_inr": 650},
        {"case_id": "CASE09", "input_type": "text", "input_value": "Bought books for 320 rupees at Crossword", "expected_total_inr": 320},
        {"case_id": "CASE10", "input_type": "text", "input_value": "Recharged metro card for 200 rupees at Gota station", "expected_total_inr": 200},
    ]

    with open(EVAL_CASES_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["case_id", "input_type", "input_value", "expected_total_inr"],
        )
        writer.writeheader()
        writer.writerows(cases)

    return cases


def main():
    generate_spoken_wavs()
    cases = write_eval_cases_csv()

    # Reset output files for clean evaluation
    for path in [EXPENSES_CSV, SHEET_CSV, TRACES_JSONL]:
        if os.path.exists(path):
            os.remove(path)

    zap_proc = ensure_mock_zap_running()
    try:
        client = get_client()
        exact_matches = 0
        completed_cases = 0
        total_tool_calls = 0

        with open(TRACES_JSONL, "w", encoding="utf-8") as tf:
            for idx, case in enumerate(cases, start=1):
                itype = case["input_type"]
                raw_val = case["input_value"]
                full_val = os.path.join(BASE_DIR, raw_val) if itype in {"image", "audio"} else raw_val
                expected_total = int(case["expected_total_inr"])

                # Count rows in sheet_rows.csv before running this case
                before_rows = 0
                if os.path.exists(SHEET_CSV):
                    with open(SHEET_CSV, "r", encoding="utf-8") as sf:
                        before_rows = len(list(csv.DictReader(sf)))

                result = process_expense(client, itype, full_val, forward_to_webhook=True)
                actual_total = int(result["extracted"]["total_inr"])
                num_calls = len(result["tool_calls"])
                total_tool_calls += num_calls

                # Count rows in sheet_rows.csv after running this case
                after_rows = 0
                if os.path.exists(SHEET_CSV):
                    with open(SHEET_CSV, "r", encoding="utf-8") as sf:
                        after_rows = len(list(csv.DictReader(sf)))

                total_ok = (actual_total == expected_total)
                row_reached_sheet = (after_rows == before_rows + 1)

                if total_ok:
                    exact_matches += 1
                if row_reached_sheet:
                    completed_cases += 1

                trace_record = {
                    "case_id": case["case_id"],
                    "input_type": itype,
                    "input_value": raw_val,
                    "expected_total_inr": expected_total,
                    "actual_total_inr": actual_total,
                    "exact_total_match": total_ok,
                    "reached_sheet_rows_csv": row_reached_sheet,
                    "tool_calls_count": num_calls,
                    "extracted": result["extracted"],
                    "tool_calls": result["tool_calls"],
                }
                tf.write(json.dumps(trace_record) + "\n")
                print(
                    f"[{idx}/10] {case['case_id']} ({itype:5s}) | expected={expected_total} "
                    f"| actual={actual_total} | match={total_ok} | sheet_ok={row_reached_sheet}"
                )

        n = len(cases)
        accuracy = round((exact_matches / n) * 100, 2)
        task_completion_rate = round((completed_cases / n) * 100, 2)
        avg_tool_calls = round(total_tool_calls / n, 2)

        print("\n=== Evaluation Summary ===")
        print(f"Accuracy (exact total match):      {accuracy}% ({exact_matches}/{n})")
        print(f"Task completion rate (sheet_rows): {task_completion_rate}% ({completed_cases}/{n})")
        print(f"Average tool calls per case:       {avg_tool_calls}")

        with open(EVAL_SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["accuracy_pct", "task_completion_rate_pct", "avg_tool_calls_per_case"],
            )
            writer.writeheader()
            writer.writerow({
                "accuracy_pct": accuracy,
                "task_completion_rate_pct": task_completion_rate,
                "avg_tool_calls_per_case": avg_tool_calls,
            })

        print(f"Saved traces to {TRACES_JSONL}")
        print(f"Saved summary to {EVAL_SUMMARY_CSV}")
    finally:
        if zap_proc is not None:
            zap_proc.terminate()
            zap_proc.wait(timeout=5)


if __name__ == "__main__":
    main()
