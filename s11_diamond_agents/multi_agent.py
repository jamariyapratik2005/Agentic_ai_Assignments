import json
import os
import time
import pandas as pd
import seaborn as sns
from google import genai
from google.genai import types

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FETCH_CSV = os.path.join(BASE_DIR, "diamonds_fetch.csv")
MESSAGES_JSONL = os.path.join(BASE_DIR, "agent_messages.jsonl")
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")


def get_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable not set. "
            "Run: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
        )
    return genai.Client(api_key=api_key)


class FetcherAgent:
    """Loads seaborn diamonds, samples 2,000 rows (random_state=42), filters by cut, saves CSV."""

    def run(self, task: dict) -> dict:
        cut = task["cut"]
        out_path = task.get("output_path", FETCH_CSV)

        df = sns.load_dataset("diamonds")
        sample_df = df.sample(n=2000, random_state=42)
        filtered_df = sample_df[sample_df["cut"].astype(str).str.lower() == cut.strip().lower()].copy()
        filtered_df.to_csv(out_path, index=False)

        return {
            "cut": cut,
            "file_path": out_path,
            "row_count": int(len(filtered_df)),
        }


class AnalystAgent:
    """Reads the fetched CSV and computes mean price per carat band, Pearson correlation, and row count."""

    def run(self, task: dict) -> dict:
        file_path = task["file_path"]
        cut = task.get("cut", "Unknown")

        df = pd.read_csv(file_path)
        row_count = int(len(df))

        under_05 = df[df["carat"] < 0.5]["price"]
        mid_05_1 = df[(df["carat"] >= 0.5) & (df["carat"] <= 1.0)]["price"]
        over_1 = df[df["carat"] > 1.0]["price"]

        mean_price_by_band = {
            "under_0.5": round(float(under_05.mean()), 2) if len(under_05) > 0 else None,
            "0.5_to_1": round(float(mid_05_1.mean()), 2) if len(mid_05_1) > 0 else None,
            "over_1": round(float(over_1.mean()), 2) if len(over_1) > 0 else None,
        }

        pearson_corr = round(float(df["price"].corr(df["carat"], method="pearson")), 4) if row_count > 1 else None

        return {
            "cut": cut,
            "row_count": row_count,
            "mean_price_per_carat_band": mean_price_by_band,
            "pearson_corr_price_carat": pearson_corr,
        }


class ReporterAgent:
    """Sends ONLY the analyst's dict to Gemini (temperature=0) to write an ~120-word report."""

    def __init__(self, client=None):
        self.client = client

    def run(self, task: dict) -> str:
        if self.client is None:
            self.client = get_client()

        analyst_dict = task["analyst_result"]
        prompt = f"""You are a diamond market reporter.
Write a clear, professional summary report of about 120 words based ONLY on the JSON data below.

STRICT CONSTRAINT:
- Do NOT invent, estimate, derive, or mention ANY number that is NOT explicitly present in the JSON dict below.
- Every single number you write in your report MUST appear verbatim in the JSON dict below.

Analyst data (JSON):
{json.dumps(analyst_dict, indent=2)}
"""
        response = self.client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0),
        )
        time.sleep(2.5)
        return (response.text or "").strip()


def _log_handoff(sender: str, receiver: str, task_desc: str, summary: str, log_path: str = MESSAGES_JSONL) -> None:
    record = {
        "from": sender,
        "to": receiver,
        "task": task_desc,
        "summary": summary,
    }
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def run_pipeline(cut: str, client=None) -> str:
    """Manager that delegates to FetcherAgent -> AnalystAgent -> ReporterAgent and logs hand-offs."""
    fetcher = FetcherAgent()
    analyst = AnalystAgent()
    reporter = ReporterAgent(client=client)

    # 1. Manager -> FetcherAgent
    _log_handoff("Manager", "FetcherAgent", f"Fetch 2000-row sample filtered by cut='{cut}'", f"Starting fetch for {cut}")
    fetch_res = fetcher.run({"cut": cut, "output_path": FETCH_CSV})
    _log_handoff(
        "FetcherAgent",
        "AnalystAgent",
        f"Analyze {fetch_res['file_path']} for cut='{cut}'",
        f"Saved {fetch_res['row_count']} rows to {os.path.basename(fetch_res['file_path'])}",
    )

    # 2. AnalystAgent -> ReporterAgent
    analyst_res = analyst.run({"file_path": fetch_res["file_path"], "cut": cut})
    _log_handoff(
        "AnalystAgent",
        "ReporterAgent",
        f"Write ~120-word report for cut='{cut}' using only analyst dict numbers",
        f"row_count={analyst_res['row_count']}, corr={analyst_res['pearson_corr_price_carat']}, bands={analyst_res['mean_price_per_carat_band']}",
    )

    # 3. ReporterAgent -> Manager
    report_text = reporter.run({"analyst_result": analyst_res})
    report_path = os.path.join(BASE_DIR, f"diamond_report_{cut.strip().lower()}.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# Diamond Report — {cut} Cut\n\n{report_text}\n")

    _log_handoff(
        "ReporterAgent",
        "Manager",
        f"Deliver final markdown report for cut='{cut}'",
        f"Saved report ({len(report_text.split())} words) to {os.path.basename(report_path)}",
    )
    return report_path


def run_task1_and_task2_tests() -> None:
    """Verify Task 1 (FetcherAgent on Ideal & Fair) and Task 2 (AnalystAgent asserts on Ideal)."""
    fetcher = FetcherAgent()
    analyst = AnalystAgent()

    # Task 1: Test FetcherAgent with 'Fair' and 'Ideal'
    fair_res = fetcher.run({"cut": "Fair"})
    assert fair_res["row_count"] > 0 and os.path.exists(fair_res["file_path"])
    print(f"[Task 1 PASS] Fair -> {fair_res}")

    ideal_res = fetcher.run({"cut": "Ideal"})
    assert ideal_res["row_count"] > 0 and os.path.exists(ideal_res["file_path"])
    print(f"[Task 1 PASS] Ideal -> {ideal_res}")

    # Task 2: Verify AnalystAgent numbers for 'Ideal' against manual pandas calculation
    agent_stats = analyst.run({"file_path": ideal_res["file_path"], "cut": "Ideal"})

    manual_df = pd.read_csv(ideal_res["file_path"])
    manual_count = len(manual_df)
    manual_under = round(float(manual_df[manual_df["carat"] < 0.5]["price"].mean()), 2)
    manual_mid = round(float(manual_df[(manual_df["carat"] >= 0.5) & (manual_df["carat"] <= 1.0)]["price"].mean()), 2)
    manual_over = round(float(manual_df[manual_df["carat"] > 1.0]["price"].mean()), 2)
    manual_corr = round(float(manual_df["price"].corr(manual_df["carat"], method="pearson")), 4)

    assert agent_stats["row_count"] == manual_count
    assert agent_stats["mean_price_per_carat_band"]["under_0.5"] == manual_under
    assert agent_stats["mean_price_per_carat_band"]["0.5_to_1"] == manual_mid
    assert agent_stats["mean_price_per_carat_band"]["over_1"] == manual_over
    assert agent_stats["pearson_corr_price_carat"] == manual_corr

    print(f"[Task 2 PASS] Ideal analyst stats verified with assert: {agent_stats}")


if __name__ == "__main__":
    # 1. Verify Tasks 1 & 2
    run_task1_and_task2_tests()

    # 2. Run Task 4 pipeline for Ideal, Good, and Fair
    if os.path.exists(MESSAGES_JSONL):
        os.remove(MESSAGES_JSONL)

    client = get_client()
    for cut_name in ["Ideal", "Good", "Fair"]:
        print(f"\nRunning pipeline for cut='{cut_name}'...")
        out_md = run_pipeline(cut_name, client=client)
        print(f"  Saved {out_md}")

    print(f"\nAll done! Hand-off log saved to {MESSAGES_JSONL}")
