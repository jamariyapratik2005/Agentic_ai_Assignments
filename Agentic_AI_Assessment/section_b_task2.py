# Section B - Task 2: Tool-Calling Delivery Agent
import json
import re


def check_restaurant_status(name):
    statuses = {
        "saravana bhavan": "Open (accepting orders until 10:30 PM, avg prep 18 mins)",
        "spice garden": "Busy (high order volume, 30 min prep delay)",
        "biryani blues": "Closed (reopens tomorrow at 11:00 AM)",
    }
    status = statuses.get(name.strip().lower(), f"Open (standard 20 min prep time)")
    return f"[Restaurant Status] {name}: {status}"


def get_estimated_delivery_time(order_id):
    etas = {
        "FD101": "14 mins (Rider Amit is 1.2 km away)",
        "FD4521": "Delayed by 40 mins (heavy rain near pickup)",
        "FD205": "22 mins (food is currently being packed)",
    }
    eta = etas.get(order_id.upper(), "25 mins (standard delivery estimate)")
    return f"[Delivery ETA] Order {order_id.upper()}: {eta}"


def apply_discount(order_id, reason):
    return f"[Discount Applied] 20% next-order voucher issued for Order {order_id.upper()} (Reason: {reason})."


def file_complaint(order_id, issue):
    ticket_id = f"CMP-{order_id.upper()}"
    return f"[Complaint Filed] Ticket {ticket_id} logged for Order {order_id.upper()} — Issue: {issue}."


TOOL_SCHEMAS = [
    {
        "name": "check_restaurant_status",
        "description": "Check whether a partnered restaurant is currently open, busy, or closed.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name of the restaurant"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "get_estimated_delivery_time",
        "description": "Get live estimated delivery time for a customer order ID.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order ID such as FD101"},
            },
            "required": ["order_id"],
        },
    },
    {
        "name": "apply_discount",
        "description": "Apply a promotional or service-recovery discount to an order.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order ID"},
                "reason": {"type": "string", "description": "Reason for the discount"},
            },
            "required": ["order_id", "reason"],
        },
    },
    {
        "name": "file_complaint",
        "description": "Register a formal customer complaint for an order issue.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order ID"},
                "issue": {"type": "string", "description": "Description of the issue"},
            },
            "required": ["order_id", "issue"],
        },
    },
]


class FoodDeliveryAgent:
    def __init__(self):
        self.log = []

    def _extract_order_id(self, query):
        match = re.search(r"\bFD\d+\b", query, re.IGNORECASE)
        return match.group(0).upper() if match else "FD101"

    def _extract_restaurant(self, query):
        for r in ["Saravana Bhavan", "Spice Garden", "Biryani Blues"]:
            if r.lower() in query.lower():
                return r
        return "Saravana Bhavan"

    def think(self, query):
        q = query.lower()
        order_id = self._extract_order_id(query)

        if any(k in q for k in ["restaurant", "open", "closed", "status"]):
            restaurant = self._extract_restaurant(query)
            tool_name = "check_restaurant_status"
            result = check_restaurant_status(restaurant)
        elif any(k in q for k in ["eta", "time", "when", "how long", "track", "arrive"]):
            tool_name = "get_estimated_delivery_time"
            result = get_estimated_delivery_time(order_id)
        elif any(k in q for k in ["discount", "coupon", "voucher", "refund"]):
            tool_name = "apply_discount"
            result = apply_discount(order_id, reason="Customer service recovery")
        elif any(k in q for k in ["complaint", "cold", "wrong", "missing", "rude", "issue"]):
            tool_name = "file_complaint"
            result = file_complaint(order_id, issue=query)
        else:
            tool_name = "get_estimated_delivery_time"
            result = get_estimated_delivery_time(order_id)

        self.log.append((query, tool_name, result))
        return result


if __name__ == "__main__":
    print("=== Section B - Task 2: Tool-Calling Delivery Agent ===\n")
    print("MCP-Style Tool Schemas:")
    print(json.dumps(TOOL_SCHEMAS, indent=2))
    print("-" * 60)

    agent = FoodDeliveryAgent()
    queries = [
        "Is Saravana Bhavan open right now?",
        "When will my order FD101 arrive?",
        "My order FD4521 was delayed, can I get a discount voucher?",
        "I want to file a complaint about cold food in order FD205.",
        "Check status of Biryani Blues please.",
    ]

    for q in queries:
        output = agent.think(q)
        print(f"Query : {q}")
        print(f"Output: {output}\n")

    print("=== Session Log ===")
    for idx, entry in enumerate(agent.log, start=1):
        print(f"{idx}. {entry}")
