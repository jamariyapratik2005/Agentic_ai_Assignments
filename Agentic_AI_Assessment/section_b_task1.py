# Section B - Task 1: AI Technique Decision Engine

def recommend_technique(update_frequency, data_in_external_docs, needs_custom_behaviour, latency_budget):
    uf = update_frequency.strip().lower()
    ext = data_in_external_docs.strip().lower()
    custom = needs_custom_behaviour.strip().lower()
    lat = latency_budget.strip().lower()

    # Decision tree with 6 distinct rule paths
    if uf == "high" and ext == "yes":
        return {
            "technique": "RAG",
            "justification": (
                "RAG is selected because the data changes frequently and lives in external documents such as live menus or catalogues. "
                "Retrieving current records at query time prevents stale answers without needing repeated retraining."
            ),
        }
    elif uf == "low" and ext == "yes" and lat == "high":
        return {
            "technique": "RAG",
            "justification": (
                "RAG is selected because the knowledge resides in external documentation and the higher latency budget allows a retrieval step. "
                "This keeps responses grounded in verified policy or FAQ documents without altering model weights."
            ),
        }
    elif uf == "low" and custom == "yes" and ext == "no":
        return {
            "technique": "Fine-Tuning",
            "justification": (
                "Fine-Tuning is selected because the task requires specialised domain behaviour on relatively stable patterns without external lookup. "
                "Training on labelled examples internalises classification boundaries and consistent output formatting."
            ),
        }
    elif custom == "yes" and lat == "low" and ext == "no":
        return {
            "technique": "Fine-Tuning",
            "justification": (
                "Fine-Tuning is selected because custom domain behaviour is needed under a strict low-latency budget. "
                "Embedding the behaviour directly into weights avoids long few-shot prompts or retrieval round-trips."
            ),
        }
    elif ext == "yes" and lat == "low" and uf == "low":
        return {
            "technique": "Prompt Engineering",
            "justification": (
                "Prompt Engineering is selected because the information updates rarely and a low-latency budget cannot afford extra retrieval calls. "
                "Compact key facts or rules can be placed directly inside the system prompt for fast responses."
            ),
        }
    else:
        return {
            "technique": "Prompt Engineering",
            "justification": (
                "Prompt Engineering is selected because the task uses general language generation without heavy external retrieval or custom model training. "
                "Clear instructions and formatting templates give fast, maintainable results with zero training overhead."
            ),
        }


if __name__ == "__main__":
    print("=== Section B - Task 1: AI Technique Decision Engine ===\n")

    scenarios = [
        (
            "Real-time menu recommendations",
            ("high", "yes", "no", "high"),
        ),
        (
            "Complaint categorisation",
            ("low", "no", "yes", "low"),
        ),
        (
            "Order confirmation message generation",
            ("low", "no", "no", "low"),
        ),
        (
            "Domain-specific FAQ answering",
            ("low", "yes", "no", "high"),
        ),
        (
            "Brand-tone delivery delay apology generator",
            ("low", "no", "yes", "high"),
        ),
    ]

    for name, args in scenarios:
        res = recommend_technique(*args)
        print(f"Scenario : {name}")
        print(f"Inputs   : update_frequency={args[0]}, external_docs={args[1]}, custom_behaviour={args[2]}, latency_budget={args[3]}")
        print(f"Technique: {res['technique']}")
        print(f"Reason   : {res['justification']}\n")
