import os
import pandas as pd


def score_run(log_df):
    df = log_df.copy()

    # 1. Autonomy: fraction of rows executed autonomously without human schedule/approval
    autonomy = float(df["autonomous"].astype(bool).mean()) if "autonomous" in df.columns and len(df) > 0 else 0.0

    # 2. Reactivity: fraction of detected demand spikes where a reorder occurred within 1 day
    spikes = df[df["spike_detected"] == True]
    if len(spikes) == 0:
        reactivity = 1.0 if (df["action"] == "REORDER_REACTIVE").any() else 0.0
    else:
        reacted_count = 0
        for _, row in spikes.iterrows():
            d = row["day"]
            item = row["item"]
            window = df[
                (df["item"] == item)
                & (df["day"] >= d)
                & (df["day"] <= d + 1)
                & (df["order_qty"] > 0)
            ]
            if len(window) > 0:
                reacted_count += 1
        reactivity = reacted_count / len(spikes)

    # 3. Proactivity: fraction of replenishment/risk events handled proactively before stock-out
    proactive_orders = int((df["action"] == "REORDER_PROACTIVE").sum())
    stockouts = int(df["stockout"].astype(bool).sum())
    human_or_late = int((df["action"] == "HUMAN_REORDER").sum())
    denom = proactive_orders + stockouts + human_or_late
    if denom == 0:
        proactivity = 0.0
    else:
        proactivity = proactive_orders / denom

    return {
        "autonomy": round(float(autonomy), 3),
        "reactivity": round(float(reactivity), 3),
        "proactivity": round(float(proactivity), 3),
    }


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    runs = {
        "agent_log.csv": pd.read_csv(os.path.join(base_dir, "agent_log.csv")),
        "ml_only_log.csv": pd.read_csv(os.path.join(base_dir, "ml_only_log.csv")),
        "react_trace.json": pd.read_json(os.path.join(base_dir, "react_trace.json")),
    }

    rows = []
    for name, df in runs.items():
        scores = score_run(df)
        rows.append({"run": name, **scores})

    scores_df = pd.DataFrame(rows)
    out_path = os.path.join(base_dir, "agent_scores.csv")
    scores_df.to_csv(out_path, index=False)
    print(scores_df.to_string(index=False))
    return scores_df


if __name__ == "__main__":
    main()

