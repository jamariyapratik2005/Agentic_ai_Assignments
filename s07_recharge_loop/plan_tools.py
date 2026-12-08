import csv
import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
USAGE_CSV = os.path.join(BASE_DIR, "recharge_usage.csv")

# Four recharge plans sorted by price (INR)
PLANS = [
    {"plan_name": "Basic 199", "price_inr": 199, "data_gb": 10.0, "calls_min": 300},
    {"plan_name": "Standard 299", "price_inr": 299, "data_gb": 25.0, "calls_min": 800},
    {"plan_name": "Plus 479", "price_inr": 479, "data_gb": 45.0, "calls_min": 1500},
    {"plan_name": "Max 719", "price_inr": 719, "data_gb": 75.0, "calls_min": 3000},
]


def generate_recharge_usage(num_subscribers: int = 80) -> str:
    """Generate recharge_usage.csv with 80 fictional mobile subscribers using np.random.seed(42)."""
    np.random.seed(42)

    plan_prices = [199, 299, 479, 719]
    rows = []

    for i in range(1, num_subscribers + 1):
        sub_id = f"SUB{i:03d}"
        data_gb = round(float(np.random.uniform(0.5, 60.0)), 2)
        calls_min = int(np.random.randint(50, 2001))
        current_plan_inr = int(np.random.choice(plan_prices))

        rows.append({
            "subscriber_id": sub_id,
            "data_gb": data_gb,
            "calls_min": calls_min,
            "current_plan_inr": current_plan_inr,
        })

    with open(USAGE_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["subscriber_id", "data_gb", "calls_min", "current_plan_inr"],
        )
        writer.writeheader()
        writer.writerows(rows)

    return USAGE_CSV


def usage_of(subscriber_id: str) -> dict:
    """Return usage details for a given subscriber_id from recharge_usage.csv."""
    if not os.path.exists(USAGE_CSV):
        generate_recharge_usage()

    with open(USAGE_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["subscriber_id"].upper() == subscriber_id.upper():
                return {
                    "subscriber_id": row["subscriber_id"],
                    "data_gb": float(row["data_gb"]),
                    "calls_min": int(row["calls_min"]),
                    "current_plan_inr": int(row["current_plan_inr"]),
                }
    return {"subscriber_id": subscriber_id, "error": "Subscriber not found."}


def recommend_plan(data_gb: float, calls_min: int) -> dict:
    """Return the cheapest of the four plans (Rs 199, 299, 479, 719) that covers the usage."""
    for plan in PLANS:
        if data_gb <= plan["data_gb"] and calls_min <= plan["calls_min"]:
            return {
                "recommended_plan": plan["plan_name"],
                "price_inr": plan["price_inr"],
                "allowance_data_gb": plan["data_gb"],
                "allowance_calls_min": plan["calls_min"],
                "requested_data_gb": data_gb,
                "requested_calls_min": calls_min,
            }

    # If usage exceeds even the top plan, return the highest tier plan with a note
    top = PLANS[-1]
    return {
        "recommended_plan": top["plan_name"],
        "price_inr": top["price_inr"],
        "allowance_data_gb": top["data_gb"],
        "allowance_calls_min": top["calls_min"],
        "requested_data_gb": data_gb,
        "requested_calls_min": calls_min,
        "note": "Usage exceeds standard tiers; highest available plan selected.",
    }


if __name__ == "__main__":
    csv_path = generate_recharge_usage(80)
    print(f"Generated 80 subscribers at {csv_path}")

    # Test 5 cases with assert
    # Case 1: Lookup subscriber SUB001
    u1 = usage_of("SUB001")
    assert u1["subscriber_id"] == "SUB001"
    assert 0.5 <= u1["data_gb"] <= 60.0

    # Case 2: Low usage -> Rs 199
    r1 = recommend_plan(5.0, 200)
    assert r1["price_inr"] == 199

    # Case 3: Medium usage -> Rs 299
    r2 = recommend_plan(20.0, 600)
    assert r2["price_inr"] == 299

    # Case 4: High data usage -> Rs 479
    r3 = recommend_plan(40.0, 1000)
    assert r3["price_inr"] == 479

    # Case 5: Very heavy usage -> Rs 719
    r4 = recommend_plan(55.0, 1800)
    assert r4["price_inr"] == 719

    print("All 5 test cases passed!")
    print(" - Case 1 usage_of('SUB001'):", u1)
    print(" - Case 2 recommend_plan(5.0, 200):", r1["recommended_plan"], f"(Rs {r1['price_inr']})")
    print(" - Case 3 recommend_plan(20.0, 600):", r2["recommended_plan"], f"(Rs {r2['price_inr']})")
    print(" - Case 4 recommend_plan(40.0, 1000):", r3["recommended_plan"], f"(Rs {r3['price_inr']})")
    print(" - Case 5 recommend_plan(55.0, 1800):", r4["recommended_plan"], f"(Rs {r4['price_inr']})")
