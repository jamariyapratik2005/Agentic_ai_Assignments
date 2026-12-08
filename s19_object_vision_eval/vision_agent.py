import csv
import json
import mimetypes
import os
import time
from datetime import datetime
from google import genai
from google.genai import types

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OBJECTS_DIR = os.path.join(BASE_DIR, "objects")
LABELS_CSV = os.path.join(BASE_DIR, "labels.csv")
VISION_RESULTS_CSV = os.path.join(BASE_DIR, "vision_results.csv")
HOME_INVENTORY_CSV = os.path.join(BASE_DIR, "home_inventory.csv")
TRACES_JSONL = os.path.join(BASE_DIR, "traces.jsonl")

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
ALLOWED_LABELS = ["steel_bottle", "remote", "stapler", "unknown"]

PROMPT_VARIANTS = {
    "v1_concise": (
        "Identify the main household object in this photo. "
        "Choose ONLY one label from: ['steel_bottle', 'remote', 'stapler', 'unknown']. "
        "Return ONLY valid JSON with keys: "
        '{"object": "<one of the 4 labels>", "confidence": <float between 0.0 and 1.0>}.'
    ),
    "v2_detailed": (
        "You are a careful home-inventory vision classifier. Inspect the shape, material, and parts of the object:\n"
        "- 'steel_bottle': cylindrical metallic/stainless steel water bottle with a neck and screw cap\n"
        "- 'remote': rectangular handheld TV/AC remote control with keypad buttons and navigation pad\n"
        "- 'stapler': desktop office stapler with a base plate, staple channel, and hinged top arm\n"
        "- 'unknown': use ONLY if the object clearly does not match any of the three categories above\n\n"
        "Return ONLY valid JSON with keys: "
        '{"object": "<steel_bottle | remote | stapler | unknown>", "confidence": <float 0.0 to 1.0>}.'
    ),
}


def get_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable not set. "
            "Run: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
        )
    return genai.Client(api_key=api_key)


def classify_object(client, photo_path: str, prompt_text: str) -> dict:
    """Send a single image to Gemini API at temperature=0 and return {'object': str, 'confidence': float}."""
    mime_type = mimetypes.guess_type(photo_path)[0] or "image/jpeg"
    with open(photo_path, "rb") as f:
        img_bytes = f.read()

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[
            types.Part.from_bytes(data=img_bytes, mime_type=mime_type),
            prompt_text,
        ],
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
        ),
    )
    raw = (response.text or "{}").strip()
    parsed = json.loads(raw)

    obj = str(parsed.get("object", "unknown")).strip().lower()
    if obj not in ALLOWED_LABELS:
        obj = "unknown"
    conf = round(float(parsed.get("confidence", 0.0)), 4)
    return {"object": obj, "confidence": conf}


def log_inventory(object_name: str, photo_name: str, inventory_path: str = HOME_INVENTORY_CSV) -> dict:
    """Tool that appends an identified object row to home_inventory.csv."""
    file_exists = os.path.exists(inventory_path)
    row = {
        "logged_at": datetime.now().isoformat(timespec="seconds"),
        "photo_name": photo_name,
        "object": object_name,
    }
    with open(inventory_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["logged_at", "photo_name", "object"])
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    return {"ok": True, "logged": row}


def load_labels(labels_path: str = LABELS_CSV) -> list[dict]:
    with open(labels_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_vision_agent(
    prompt_variant: str = "v1_concise",
    vision_results_path: str | None = VISION_RESULTS_CSV,
    inventory_path: str = HOME_INVENTORY_CSV,
    traces_path: str = TRACES_JSONL,
    pause_seconds: float = 2.0,
) -> dict:
    """
    Run the multimodal object classification + log_inventory agent across all 12 photos.
    Saves:
      - vision_results.csv (with accuracy)
      - home_inventory.csv (via log_inventory tool)
      - traces.jsonl (one JSON line per run with each step's tool, arguments, ok flag, seconds)
    """
    if prompt_variant not in PROMPT_VARIANTS:
        raise ValueError(f"Unknown prompt_variant '{prompt_variant}'. Choose from {list(PROMPT_VARIANTS.keys())}")

    prompt_text = PROMPT_VARIANTS[prompt_variant]
    client = get_client()
    items = load_labels(LABELS_CSV)

    # Start fresh for this run
    for out_file in [vision_results_path, inventory_path, traces_path]:
        if out_file and os.path.exists(out_file):
            os.remove(out_file)

    result_rows = []
    correct_count = 0

    with open(traces_path, "w", encoding="utf-8") as tf:
        for idx, item in enumerate(items, start=1):
            fname = item["filename"].strip()
            true_obj = item["true_object"].strip().lower()
            photo_path = fname if os.path.isabs(fname) else os.path.join(OBJECTS_DIR, os.path.basename(fname))

            steps = []

            # Step 1: Vision classification via Gemini API
            t0 = time.perf_counter()
            try:
                pred = classify_object(client, photo_path, prompt_text)
                s1_sec = round(time.perf_counter() - t0, 4)
                steps.append({
                    "step": 1,
                    "tool": "gemini_vision_classify",
                    "arguments": {"photo_name": os.path.basename(fname), "prompt_variant": prompt_variant},
                    "ok": True,
                    "seconds": s1_sec,
                    "output": pred,
                })
                pred_obj = pred["object"]
                conf = pred["confidence"]
            except Exception as exc:
                s1_sec = round(time.perf_counter() - t0, 4)
                steps.append({
                    "step": 1,
                    "tool": "gemini_vision_classify",
                    "arguments": {"photo_name": os.path.basename(fname), "prompt_variant": prompt_variant},
                    "ok": False,
                    "seconds": s1_sec,
                    "error": str(exc),
                })
                pred_obj = "unknown"
                conf = 0.0

            # Step 2: Call log_inventory(object, photo_name) tool
            t1 = time.perf_counter()
            try:
                inv_res = log_inventory(pred_obj, os.path.basename(fname), inventory_path=inventory_path)
                s2_sec = round(time.perf_counter() - t1, 4)
                steps.append({
                    "step": 2,
                    "tool": "log_inventory",
                    "arguments": {"object": pred_obj, "photo_name": os.path.basename(fname)},
                    "ok": bool(inv_res.get("ok", True)),
                    "seconds": s2_sec,
                })
            except Exception as exc:
                s2_sec = round(time.perf_counter() - t1, 4)
                steps.append({
                    "step": 2,
                    "tool": "log_inventory",
                    "arguments": {"object": pred_obj, "photo_name": os.path.basename(fname)},
                    "ok": False,
                    "seconds": s2_sec,
                    "error": str(exc),
                })

            is_correct = (pred_obj == true_obj)
            if is_correct:
                correct_count += 1

            result_rows.append({
                "filename": os.path.basename(fname),
                "true_object": true_obj,
                "predicted_object": pred_obj,
                "confidence": conf,
                "correct": is_correct,
            })

            trace_line = {
                "run_id": idx,
                "prompt_variant": prompt_variant,
                "photo_name": os.path.basename(fname),
                "true_object": true_obj,
                "predicted_object": pred_obj,
                "steps": steps,
            }
            tf.write(json.dumps(trace_line) + "\n")

            print(
                f"[{idx:02d}/{len(items)}] ({prompt_variant}) {os.path.basename(fname):15s} | "
                f"true={true_obj:12s} | pred={pred_obj:12s} | conf={conf:.2f} | ok={is_correct}"
            )
            if idx < len(items) and pause_seconds > 0:
                time.sleep(pause_seconds)

    accuracy_pct = round((correct_count / len(items)) * 100.0, 2) if items else 0.0

    if vision_results_path:
        with open(vision_results_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["filename", "true_object", "predicted_object", "confidence", "correct", "accuracy_pct"],
            )
            writer.writeheader()
            for r in result_rows:
                writer.writerow({**r, "accuracy_pct": accuracy_pct})

    print(f"\n[{prompt_variant}] Accuracy: {accuracy_pct}% ({correct_count}/{len(items)})")
    if vision_results_path:
        print(f"Saved vision results to {vision_results_path}")
    print(f"Saved inventory to {inventory_path}")
    print(f"Saved traces to {traces_path}")

    return {
        "prompt_variant": prompt_variant,
        "total": len(items),
        "correct": correct_count,
        "accuracy_pct": accuracy_pct,
    }


if __name__ == "__main__":
    run_vision_agent(
        prompt_variant="v1_concise",
        vision_results_path=VISION_RESULTS_CSV,
        inventory_path=HOME_INVENTORY_CSV,
        traces_path=TRACES_JSONL,
        pause_seconds=2.0,
    )
