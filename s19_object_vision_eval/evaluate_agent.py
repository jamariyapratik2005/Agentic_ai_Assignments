import csv
import json
import os

from vision_agent import (
    BASE_DIR,
    LABELS_CSV,
    HOME_INVENTORY_CSV,
    TRACES_JSONL,
    run_vision_agent,
)

EVAL_TABLE_CSV = os.path.join(BASE_DIR, "agent_eval_table.csv")


def compute_metrics_from_files(
    variant_name: str,
    labels_path: str = LABELS_CSV,
    inventory_path: str = HOME_INVENTORY_CSV,
    traces_path: str = TRACES_JSONL,
) -> dict:
    """
    Read labels.csv, home_inventory.csv, and traces.jsonl and compute:
      - accuracy_pct
      - task_completion_rate_pct (a row logged in home_inventory.csv with the correct object)
      - mean_steps_per_run
      - runs_with_repeated_tool_call
    """
    with open(labels_path, "r", encoding="utf-8") as f:
        label_rows = list(csv.DictReader(f))
    truth_by_photo = {
        os.path.basename(r["filename"].strip()): r["true_object"].strip().lower()
        for r in label_rows
    }
    total_photos = len(truth_by_photo)

    with open(inventory_path, "r", encoding="utf-8") as f:
        inv_rows = list(csv.DictReader(f))
    inv_by_photo = {
        os.path.basename(r["photo_name"].strip()): r["object"].strip().lower()
        for r in inv_rows
    }

    traces = []
    with open(traces_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                traces.append(json.loads(line))

    # Accuracy from traces (or inventory predictions)
    correct_preds = 0
    for tr in traces:
        p_name = os.path.basename(tr["photo_name"])
        pred_obj = str(tr.get("predicted_object", "")).strip().lower()
        if pred_obj == truth_by_photo.get(p_name):
            correct_preds += 1

    # Task completion rate: row logged in home_inventory.csv with the correct object
    completed_tasks = 0
    for p_name, true_obj in truth_by_photo.items():
        if inv_by_photo.get(p_name) == true_obj:
            completed_tasks += 1

    # Trace metrics: mean steps per run & runs with a repeated tool call
    step_counts = []
    repeated_tool_runs = 0
    for tr in traces:
        steps = tr.get("steps", [])
        step_counts.append(len(steps))
        tool_names = [s.get("tool") for s in steps]
        if len(tool_names) != len(set(tool_names)):
            repeated_tool_runs += 1

    accuracy_pct = round((correct_preds / total_photos) * 100.0, 2) if total_photos else 0.0
    tcr_pct = round((completed_tasks / total_photos) * 100.0, 2) if total_photos else 0.0
    mean_steps = round(sum(step_counts) / len(step_counts), 2) if step_counts else 0.0

    return {
        "prompt_variant": variant_name,
        "total_runs": len(traces),
        "accuracy_pct": accuracy_pct,
        "task_completion_rate_pct": tcr_pct,
        "mean_steps_per_run": mean_steps,
        "runs_with_repeated_tool_call": repeated_tool_runs,
    }


def main():
    # Ensure Variant 1 files (home_inventory.csv, traces.jsonl) exist; run if missing
    if not (os.path.exists(HOME_INVENTORY_CSV) and os.path.exists(TRACES_JSONL)):
        print("Running Variant 1 (v1_concise) first...")
        run_vision_agent(
            prompt_variant="v1_concise",
            inventory_path=HOME_INVENTORY_CSV,
            traces_path=TRACES_JSONL,
            pause_seconds=2.0,
        )

    metrics_v1 = compute_metrics_from_files(
        variant_name="v1_concise",
        labels_path=LABELS_CSV,
        inventory_path=HOME_INVENTORY_CSV,
        traces_path=TRACES_JSONL,
    )
    print("\nVariant 1 Metrics:", metrics_v1)

    # Run Variant 2 (v2_detailed) into separate inventory & trace files, then evaluate
    v2_inv = os.path.join(BASE_DIR, "home_inventory_v2.csv")
    v2_traces = os.path.join(BASE_DIR, "traces_v2.jsonl")

    print("\nRunning Variant 2 (v2_detailed)...")
    run_vision_agent(
        prompt_variant="v2_detailed",
        vision_results_path=None,
        inventory_path=v2_inv,
        traces_path=v2_traces,
        pause_seconds=2.0,
    )

    metrics_v2 = compute_metrics_from_files(
        variant_name="v2_detailed",
        labels_path=LABELS_CSV,
        inventory_path=v2_inv,
        traces_path=v2_traces,
    )
    print("\nVariant 2 Metrics:", metrics_v2)

    fieldnames = [
        "prompt_variant",
        "total_runs",
        "accuracy_pct",
        "task_completion_rate_pct",
        "mean_steps_per_run",
        "runs_with_repeated_tool_call",
    ]
    with open(EVAL_TABLE_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(metrics_v1)
        writer.writerow(metrics_v2)

    print(f"\nSaved comparison table for both prompt variants to {EVAL_TABLE_CSV}")


if __name__ == "__main__":
    main()
