import os
import random
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


ITEMS = ["sugar", "rice", "atta", "dal", "tea"]
BASE_DEMAND = {"sugar": 6, "rice": 5, "atta": 5, "dal": 4, "tea": 4}


def train_forecasters(sales_csv):
    df = pd.read_csv(sales_csv)
    models = {}
    for item in ITEMS:
        tmp = pd.DataFrame({
            "day": df["day"],
            "day_of_week": df["day_of_week"],
            "prev_7d_mean": df[item].shift(1).rolling(7, min_periods=1).mean(),
            "target": df[item],
        }).dropna()
        train = tmp[tmp["day"] <= 90]
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(train[["day_of_week", "prev_7d_mean"]], train["target"])
        models[item] = rf
    return models, df


def generate_sim_demand(days=30, seed=42):
    random.seed(seed)
    rows = []
    for day in range(1, days + 1):
        dow = (day - 1) % 7
        mult = 1.4 if dow >= 5 else 1.0
        day_demand = {}
        for item in ITEMS:
            val = int(round(BASE_DEMAND[item] * mult)) + random.randint(-1, 1)
            day_demand[item] = max(1, val)
        if day == 12:
            day_demand["sugar"] *= 3
        rows.append((day, dow, day_demand))
    return rows


class StockAgent:
    def __init__(self, sales_csv, initial_stock=40, lead_time=2):
        self.initial_stock = initial_stock
        self.lead_time = lead_time
        self.models, sales_df = train_forecasters(sales_csv)
        self.history = {item: list(sales_df[item].tail(7)) for item in ITEMS}

    def forecast_next_days(self, item, start_dow, n_days=3):
        hist = list(self.history[item][-7:])
        preds = []
        for k in range(1, n_days + 1):
            dow = (start_dow + k) % 7
            mean_7d = float(np.mean(hist[-7:]))
            X = pd.DataFrame([[dow, mean_7d]], columns=["day_of_week", "prev_7d_mean"])
            pred = max(1.0, float(self.models[item].predict(X)[0]))
            preds.append(pred)
            hist.append(pred)
        return preds

    def run_simulation(self, days=30, seed=42, log_path="agent_log.csv"):
        sim_demand = generate_sim_demand(days=days, seed=seed)
        stock = {item: self.initial_stock for item in ITEMS}
        pending = {item: [] for item in ITEMS}  # list of (arrival_day, qty)
        logs = []

        for day, dow, demands in sim_demand:
            for item in ITEMS:
                # 1. Receive orders arriving today
                arrived = sum(q for arr_d, q in pending[item] if arr_d == day)
                pending[item] = [(arr_d, q) for arr_d, q in pending[item] if arr_d > day]
                stock[item] += arrived
                opening = stock[item]

                # 2. Fulfill today's demand
                demand = demands[item]
                sold = min(opening, demand)
                closing = opening - sold
                stock[item] = closing
                stockout = sold < demand

                # 3. Check demand spike (reactivity) before updating 7-day baseline
                prev_mean = float(np.mean(self.history[item][-7:]))
                spike_detected = demand >= 2.0 * prev_mean
                self.history[item].append(demand)

                # 4. Forecast next 3 days (lead_time + 1) to check proactive reorder
                preds = self.forecast_next_days(item, dow, n_days=self.lead_time + 1)
                forecast_next = round(preds[0], 2)

                proj = closing
                predicted_stockout_day = None
                for k, p in enumerate(preds, start=1):
                    proj += sum(q for arr_d, q in pending[item] if arr_d == day + k)
                    proj -= p
                    if proj <= 2:
                        predicted_stockout_day = day + k
                        break

                pending_qty = sum(q for _, q in pending[item])
                action = "HOLD"
                order_qty = 0

                # Reactivity: reorder within 1 day on demand spike
                if spike_detected:
                    target = int(round(max(35, demand * 2)))
                    order_qty = max(15, target - (closing + pending_qty))
                    pending[item].append((day + self.lead_time, order_qty))
                    action = "REORDER_REACTIVE"
                # Proactivity: reorder 1 day before predicted stock-out window (day + lead_time + 1)
                elif predicted_stockout_day is not None and pending_qty == 0:
                    target = 35
                    order_qty = max(15, target - (closing + pending_qty))
                    pending[item].append((day + self.lead_time, order_qty))
                    action = "REORDER_PROACTIVE"

                logs.append({
                    "day": day,
                    "item": item,
                    "opening_stock": opening,
                    "received_qty": arrived,
                    "demand": demand,
                    "sold_qty": sold,
                    "closing_stock": closing,
                    "forecast_next_day": forecast_next,
                    "predicted_stockout_day": predicted_stockout_day,
                    "spike_detected": spike_detected,
                    "action": action,
                    "order_qty": order_qty,
                    "stockout": stockout,
                    "autonomous": True,
                })

        log_df = pd.DataFrame(logs)
        log_df.to_csv(log_path, index=False)
        return log_df


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sales_path = os.path.join(base_dir, "kirana_sales.csv")
    log_path = os.path.join(base_dir, "agent_log.csv")
    agent = StockAgent(sales_path)
    df_log = agent.run_simulation(days=30, seed=42, log_path=log_path)
    print(f"Saved {len(df_log)} rows to {log_path}")
    print("Stock-out rows:", int(df_log["stockout"].sum()))
    print("Actions summary:\n", df_log["action"].value_counts())

