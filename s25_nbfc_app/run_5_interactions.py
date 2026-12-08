import json
import os
from datetime import datetime
from officer_assistant import BASE_DIR, MEMORY_JSON, get_client, run_officer_turn

SESSION_JSON = os.path.join(BASE_DIR, "app_session.json")


def main():
    if os.path.exists(MEMORY_JSON):
        os.remove(MEMORY_JSON)

    client = get_client()
    interactions = [
        "Hi! Good morning, ready for today's field visits.",
        "Look up loan application A0042 and set my preferred city to Surat.",
        "What is the monthly EMI for that applicant?",
        "Is it safe to visit my preferred city in the next 6 hours?",
        "Share 3 latest headlines about RBI repo rate.",
    ]

    messages = []
    for idx, q in enumerate(interactions, start=1):
        print(f"[{idx}/5] User: {q}")
        messages.append({"role": "user", "content": q})
        res = run_officer_turn(client, q, memory_path=MEMORY_JSON)
        print(f"      Intent: {res['intent']} | Tools: {[t['tool'] for t in res['tool_calls']]}")
        print(f"      Reply:  {res['answer']}\n")
        messages.append({
            "role": "assistant",
            "content": res["answer"],
            "original_question": q,
            "resolved_question": res["resolved_question"],
            "intent": res["intent"],
            "intent_reason": res["intent_reason"],
            "tool_calls": res["tool_calls"],
        })

    export_payload = {
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "app": "Sabarmati FinServe NBFC Field Officer Assistant",
        "memory": res["memory"],
        "messages": messages,
    }
    with open(SESSION_JSON, "w", encoding="utf-8") as f:
        json.dump(export_payload, f, indent=2)

    print(f"Saved 5-interaction session to {SESSION_JSON}")


if __name__ == "__main__":
    main()
