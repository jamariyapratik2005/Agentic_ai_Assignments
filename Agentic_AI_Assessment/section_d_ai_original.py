# Section D - Step 1: AI-Generated Original ReAct Support Code (contains bug on missing order)

ORDERS_DB = {
    "FD4521": {"status": "delivered", "delay_mins": 40, "amount": 540, "cold_food": True},
    "FD3310": {"status": "delivered", "delay_mins": 5, "amount": 250, "cold_food": False},
}


def lookup_order_status(order_id):
    if order_id not in ORDERS_DB:
        return {"error": f"Order {order_id} not found"}
    return ORDERS_DB[order_id]


def check_refund_eligibility(order_id):
    order = ORDERS_DB[order_id]  # BUG: crashes with KeyError if order_id doesn't exist
    if order["delay_mins"] >= 30 or order["cold_food"]:
        return {"eligible": True, "offer": "50% refund or Rs. 200 voucher"}
    return {"eligible": False, "offer": "No refund; delivery was within SLA"}


def run_react_support(order_id, complaint):
    print(f"Query: Order {order_id} - {complaint}\n")

    # Cycle 1
    print(f"Thought 1: I should check the status and delay details for order {order_id}.")
    print(f"Action 1 : lookup_order_status('{order_id}')")
    obs1 = lookup_order_status(order_id)
    print(f"Observation 1: {obs1}\n")

    # Cycle 2 (BUG: ignores 'error' in obs1 and calls check_refund_eligibility anyway)
    print(f"Thought 2: Now let me check refund eligibility for {order_id}.")
    print(f"Action 2 : check_refund_eligibility('{order_id}')")
    obs2 = check_refund_eligibility(order_id)
    print(f"Observation 2: {obs2}\n")

    print(f"Final Response: Based on policy, outcome is: {obs2['offer']}")


if __name__ == "__main__":
    run_react_support("FD4521", "40 mins late and cold food")
    print("-" * 50)
    run_react_support("FD9999", "Order never showed up")
