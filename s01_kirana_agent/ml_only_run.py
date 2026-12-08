import os
import numpy as np
import pandas as pd
from kirana_agent import ITEMS, generate_sim_demand, train_forecasters


def run_ml_only(sales_csv, agent_log_csv, out_log_csv, days=30, initial_stock=40, lead_time=2):
    models, sales_df = train_forecasters(sales_csv)
    history = {item: list(sales_df[item].tail(7)) for item in ITEMS}
    sim_demand = generate_sim_demand(days=days, seed=42)

    stock = {item: initial_stock for item in ITEMS}
    pending = {item: [] for item in ITEMS}
    logs = []

    for day, dow, demands in sim_demand:
        for item in ITEMS:
            arrived = sum(q for arr_d, q in pending[item] if arr_d == day)
            pending[item] = [(arr_d, q) for arr_d, q in pending[item] if arr_d > day]
            stock[item] += arrived
            opening = stock[item]

            demand = demands[item]
            sold = min(opening, demand)
            closing = opening - sold
            stock[item] = closing
            stockout = sold < demand

            prev_mean = float(np.mean(history[item][-7:]))
            spike_detected = demand >= 2.0 * prev_mean
            history[item].append(demand)

            # RandomForest forecast for next day and 7-day horizon
            temp_hist = list(history[item][-7:])
            preds_7d = []
            for k in range(1, 8):
                next_dow = (dow + k) % 7
                m7 = float(np.mean(temp_hist[-7:]))
                X = pd.DataFrame([[next_dow, m7]], columns=["day_of_week", "prev_7d_mean"])
                p = max(1.0, float(models[item].predict(X)[0]))
                preds_7d.append(p)
                temp_hist.append(p)

            forecast_next = round(preds_7d[0], 2)
            pending_qty = sum(q for _, q in pending[item])
            action = "HOLD"
            order_qty = 0

            # Human checks forecast and orders only on every 7th day
            if day % 7 == 0:
                needed = int(round(sum(preds_7d) + 5 - (closing + pending_qty)))
                if needed > 0:
                    order_qty = needed
                    pending[item].append((day + lead_time, order_qty))
                    action = "HUMAN_REORDER"

            logs.append({
                "day": day,
                "item": item,
                "opening_stock": opening,
                "received_qty": arrived,
                "demand": demand,
                "sold_qty": sold,
                "closing_stock": closing,
                "forecast_next_day": forecast_next,
                "predicted_stockout_day": None,
                "spike_detected": spike_detected,
                "action": action,
                "order_qty": order_qty,
                "stockout": stockout,
                "autonomous": False,
            })

    ml_df = pd.DataFrame(logs)
    ml_df.to_csv(out_log_csv, index=False)

    agent_df = pd.read_csv(agent_log_csv)
    comparison = pd.DataFrame([
        {
            "run": "StockAgent (agent_log.csv)",
            "stockout_item_days": int(agent_df["stockout"].sum()),
            "unique_stockout_days": int(agent_df.loc[agent_df["stockout"], "day"].nunique()),
        },
        {
            "run": "ML Only + 7-Day Human (ml_only_log.csv)",
            "stockout_item_days": int(ml_df["stockout"].sum()),
            "unique_stockout_days": int(ml_df.loc[ml_df["stockout"], "day"].nunique()),
        },
    ])
    print(comparison.to_string(index=False))
    return ml_df, comparison


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    run_ml_only(
        sales_csv=os.path.join(base_dir, "kirana_sales.csv"),
        agent_log_csv=os.path.join(base_dir, "agent_log.csv"),
        out_log_csv=os.path.join(base_dir, "ml_only_log.csv"),
    )

