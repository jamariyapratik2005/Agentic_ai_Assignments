# Section B - Task 3: Memory-Aware Strategy Selector

memory = {}


def prompt_template_response(query):
    return f"[Prompt Template] Quick response for '{query}': Your request has been processed cleanly."


def rag_lookup_response(query):
    return f"[RAG Lookup] Retrieved live restaurant menu & item availability matching '{query}'."


def fine_tuned_response(query):
    return f"[Fine-Tuned Model] Classified returning customer complaint '{query}' and triggered priority resolution."


def _get_or_init_user(user_id):
    
    if user_id not in memory:
        memory[user_id] = {
            "interaction_count": 0,
            "preferred_cuisine": None,
            "last_complaint": None,
        }
    return memory[user_id]


def decide_strategy(user_id, query):
    user_mem = _get_or_init_user(user_id)
    q = query.lower()

    is_complaint = any(w in q for w in ["complaint", "late", "cold", "missing", "wrong", "refund"])
    is_menu_query = any(w in q for w in ["menu", "dish", "item", "biryani", "dosa", "pizza", "recommend"])

    # Select fine_tuned for complaint-type queries after 3+ interactions
    if is_complaint and user_mem["interaction_count"] >= 3:
        strategy = "fine_tuned"
        response = fine_tuned_response(query)
    elif is_menu_query:
        strategy = "rag_lookup"
        response = rag_lookup_response(query)
    else:
        strategy = "prompt_template"
        response = prompt_template_response(query)

    # Update per-user memory after interaction
    user_mem["interaction_count"] += 1
    for cuisine in ["south indian", "north indian", "italian", "chinese", "biryani"]:
        if cuisine in q:
            user_mem["preferred_cuisine"] = cuisine.title()
            break
    if is_complaint:
        user_mem["last_complaint"] = query

    return strategy, response


if __name__ == "__main__":
    print("=== Section B - Task 3: Memory-Aware Strategy Selector ===\n")

    uid = "user_07"
    interactions = [
        "Hi, can you confirm my order #FD101?",
        "Show me South Indian dosa items on the menu.",
        "The first order arrived slightly late.",
        "Can you recommend a Biryani dish from the menu?",
        "My food is cold again, I want to file a complaint.",
        "Still waiting on my refund for this late order.",
    ]

    for step, q in enumerate(interactions, start=1):
        strategy, resp = decide_strategy(uid, q)
        print(f"Interaction {step}: {q}")
        print(f"Strategy     : {strategy}")
        print(f"Response     : {resp}")
        print(f"Memory State : {memory[uid]}\n")
