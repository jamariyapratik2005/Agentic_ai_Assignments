# Section D - Step 2: Corrected ReAct Support Code (handles not-found / error observations cleanly)

ORDERS_DB = {
    "FD4521": {"status": "delivered", "delay_mins": 40, "amount": 540, "cold_food": True},
    "FD3310": {"status": "delivered", "delay_mins": 5, "amount": 250, "cold_food": False},
}


def lookup_order_status(order_id):
    oid = order_id.strip().upper()
    if oid not in ORDERS_DB:
        return {"found": False, "error": f"Order {oid} not found in database"}
    return {"found": True, **ORDERS_DB[oid]}


def check_refund_eligibility(order_id):
    oid = order_id.strip().upper()
    if oid not in ORDERS_DB:
        return {"found": False, "eligible": False, "offer": "Cannot verify eligibility for unknown order"}
    order = ORDERS_DB[oid]
    if order["delay_mins"] >= 30 or order["cold_food"]:
        return {"found": True, "eligible": True, "offer": "50% refund or Rs. 200 voucher"}
    return {"found": True, "eligible": False, "offer": "No refund; delivery was within SLA"}


def run_react_support(order_id, complaint):
    print(f"Query: Order {order_id} - {complaint}\n")

    # Cycle 1: Look up order status
    print(f"Thought 1: I need to verify the status and delay details for order {order_id}.")
    print(f"Action 1 : lookup_order_status('{order_id}')")
    obs1 = lookup_order_status(order_id)
    print(f"Observation 1: {obs1}\n")

    # Cycle 2: Branch reasoning based on Observation 1 instead of blindly proceeding
    if "error" in obs1 or not obs1.get("found"):
        print(
            f"Thought 2: Observation 1 reported '{obs1.get('error')}'. "
            "Calling check_refund_eligibility will fail or return invalid data, so I should ask the user to confirm the order ID or escalate."
        )
        print("Action 2 : request_order_verification()")
        obs2 = {"verified": False, "message": "Prompted customer to re-check order ID (valid format e.g. FD4521)."}
        print(f"Observation 2: {obs2}\n")
        print(
            f"Final Response: I could not find order '{order_id}' in our system. "
            "Please double-check your order ID from the receipt or share your registered phone number so I can assist."
        )
        return

    print(f"Thought 2: Order {order_id} exists (delay={obs1['delay_mins']} mins, cold={obs1['cold_food']}). Checking refund policy now.")
    print(f"Action 2 : check_refund_eligibility('{order_id}')")
    obs2 = check_refund_eligibility(order_id)
    print(f"Observation 2: {obs2}\n")

    print(f"Final Response: For order {order_id}, eligibility result: {obs2['offer']}.")


if __name__ == "__main__":
    run_react_support("FD4521", "40 mins late and cold food")
    print("-" * 50)
    run_react_support("FD9999", "Order never showed up")
