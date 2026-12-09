# Section C - Mini Project: Agentic Food Delivery Assistant
import json


TOOL_SCHEMAS = [
    {
        "name": "place_order",
        "description": "Place a food delivery order and record its cuisine and order ID.",
        "parameters": {
            "type": "object",
            "properties": {
                "restaurant": {"type": "string"},
                "item": {"type": "string"},
                "cuisine": {"type": "string"},
            },
            "required": ["restaurant", "item", "cuisine"],
        },
    },
    {
        "name": "track_order",
        "description": "Track live delivery status and ETA of an order ID.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
            },
            "required": ["order_id"],
        },
    },
    {
        "name": "file_complaint",
        "description": "File a complaint for an order and trigger service recovery.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "issue": {"type": "string"},
            },
            "required": ["order_id", "issue"],
        },
    },
    {
        "name": "get_recommendations",
        "description": "Get personalised dish recommendations based on preferred cuisine.",
        "parameters": {
            "type": "object",
            "properties": {
                "cuisine": {"type": "string"},
            },
            "required": ["cuisine"],
        },
    },
]

CUISINE_MENUS = {
    "South Indian": ["Masala Dosa - Saravana Bhavan", "Ghee Roast Idli - MTR", "Filter Coffee Combo"],
    "North Indian": ["Paneer Butter Masala - Spice Garden", "Dal Makhani Thali", "Garlic Naan Platter"],
    "Biryani": ["Hyderabadi Dum Biryani - Biryani Blues", "Paneer Tikka Biryani"],
    "Chinese": ["Veg Hakka Noodles - Wok Express", "Chilli Paneer Bowl"],
}


def place_order(restaurant, item, cuisine, order_counter):
    order_id = f"FD{100 + order_counter}"
    return order_id, f"Order {order_id} placed: {item} from {restaurant} ({cuisine}). Estimated delivery: 25 mins."


def track_order(order_id, orders_placed):
    if order_id in orders_placed:
        return f"Order {order_id} is out for delivery — Rider is 8 mins away."
    return f"Order {order_id} status: Preparing in kitchen (ETA 20 mins)."


def file_complaint(order_id, issue):
    return f"Complaint logged for {order_id} ('{issue}'). Priority review & Rs. 100 recovery credit queued."


def get_recommendations(cuisine):
    dishes = CUISINE_MENUS.get(cuisine, ["Masala Dosa - Saravana Bhavan", "Paneer Tikka Bowl", "Veg Biryani"])
    return f"Top picks ({cuisine or 'Popular'}): " + ", ".join(dishes)


def decide_response_strategy(action_type, memory):
    # Fine-tuned handler for repeat complaints or complaints after 2+ interactions
    if action_type == "file_complaint" and (memory["complaints_filed"] >= 1 or memory["interaction_count"] >= 2):
        return "fine_tuned"
    # RAG lookup for live menus / recommendations or active order tracking
    if action_type in ("get_recommendations", "track_order"):
        return "rag"
    # Fine-tuned when customer has an established preference history on repeat orders
    if action_type == "place_order" and len(memory["orders_placed"]) >= 1:
        return "fine_tuned"
    return "prompt"


def main():
    print("=== Section C: Agentic Food Delivery Assistant ===\n")
    print("MCP-Style Tool Schemas:")
    print(json.dumps(TOOL_SCHEMAS, indent=2))
    print("-" * 60)

    session_memory = {
        "orders_placed": [],
        "complaints_filed": 0,
        "preferred_cuisine": None,
        "interaction_count": 0,
    }
    session_log = []

    while True:
        print("\nMenu:")
        print("1. Place Order")
        print("2. Track Order")
        print("3. File Complaint")
        print("4. Get Personalised Recommendations")
        print("5. Exit & Print Session Summary")

        choice = input("Select an option (1-5): ").strip()

        if choice == "1":
            restaurant = input("Restaurant name: ").strip() or "Saravana Bhavan"
            item = input("Dish name: ").strip() or "Masala Dosa"
            default_cuisine = session_memory["preferred_cuisine"] or "South Indian"
            cuisine = input(f"Cuisine [{default_cuisine}]: ").strip() or default_cuisine

            print(f"\n[Thought] User wants to order {item} from {restaurant}. Calling place_order().")
            strategy = decide_response_strategy("place_order", session_memory)
            order_id, result = place_order(restaurant, item, cuisine, len(session_memory["orders_placed"]) + 1)

            session_memory["orders_placed"].append(order_id)
            session_memory["preferred_cuisine"] = cuisine
            session_memory["interaction_count"] += 1

            args = {"restaurant": restaurant, "item": item, "cuisine": cuisine}
            session_log.append(("Place Order", "place_order", args, strategy, result))
            print(f"[Action] place_order({args})")
            print(f"[Observation] {result}")
            print(f"[Strategy] {strategy}")

        elif choice == "2":
            default_oid = session_memory["orders_placed"][-1] if session_memory["orders_placed"] else "FD101"
            order_id = input(f"Order ID [{default_oid}]: ").strip() or default_oid

            print(f"\n[Thought] User wants live tracking for {order_id}. Calling track_order().")
            strategy = decide_response_strategy("track_order", session_memory)
            result = track_order(order_id, session_memory["orders_placed"])

            session_memory["interaction_count"] += 1
            args = {"order_id": order_id}
            session_log.append(("Track Order", "track_order", args, strategy, result))
            print(f"[Action] track_order({args})")
            print(f"[Observation] {result}")
            print(f"[Strategy] {strategy}")

        elif choice == "3":
            default_oid = session_memory["orders_placed"][-1] if session_memory["orders_placed"] else "FD101"
            order_id = input(f"Order ID [{default_oid}]: ").strip() or default_oid
            issue = input("Describe the issue: ").strip() or "Food arrived cold"

            print(f"\n[Thought] User has an issue with {order_id}. Checking memory (complaints={session_memory['complaints_filed']}) and calling file_complaint().")
            strategy = decide_response_strategy("file_complaint", session_memory)
            result = file_complaint(order_id, issue)

            session_memory["complaints_filed"] += 1
            session_memory["interaction_count"] += 1
            args = {"order_id": order_id, "issue": issue}
            session_log.append(("File Complaint", "file_complaint", args, strategy, result))
            print(f"[Action] file_complaint({args})")
            print(f"[Observation] {result}")
            print(f"[Strategy] {strategy}")

        elif choice == "4":
            pref = session_memory["preferred_cuisine"]
            cuisine = input(f"Preferred cuisine [{pref or 'Any'}]: ").strip() or (pref or "South Indian")

            print(f"\n[Thought] Using remembered cuisine preference ({cuisine}) to retrieve recommendations via RAG.")
            strategy = decide_response_strategy("get_recommendations", session_memory)
            result = get_recommendations(cuisine)

            session_memory["preferred_cuisine"] = cuisine
            session_memory["interaction_count"] += 1
            args = {"cuisine": cuisine}
            session_log.append(("Get Recommendations", "get_recommendations", args, strategy, result))
            print(f"[Action] get_recommendations({args})")
            print(f"[Observation] {result}")
            print(f"[Strategy] {strategy}")

        elif choice == "5":
            print("\n" + "=" * 60)
            print("SESSION REPORT")
            print("=" * 60)
            if not session_log:
                print("No actions taken in this session.")
            else:
                for idx, (action_label, tool_name, args, strat, res) in enumerate(session_log, start=1):
                    print(f"{idx}. Action: {action_label} | Tool: {tool_name}({args}) | Strategy: {strat}")
                    print(f"   Result: {res}")
            print("\nFinal session_memory:")
            print(json.dumps(session_memory, indent=2))
            print("=" * 60)
            break
        else:
            print("Invalid choice. Please enter 1, 2, 3, 4, or 5.")


if __name__ == "__main__":
    main()
