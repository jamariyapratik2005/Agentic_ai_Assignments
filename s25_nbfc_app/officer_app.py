import json
import os
from datetime import datetime
import streamlit as st

from officer_assistant import (
    MEMORY_JSON,
    get_client,
    load_memory,
    save_memory,
    run_officer_turn,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="Sabarmati FinServe NBFC — Field Officer Assistant",
    page_icon="🏦",
    layout="wide",
)

# Initialize session_state chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

if "memory" not in st.session_state:
    st.session_state.memory = load_memory(MEMORY_JSON)

# --- Sidebar: Saved Memory + Export Download Button ---
with st.sidebar:
    st.header("🧠 Assistant Memory")
    mem = load_memory(MEMORY_JSON)
    st.session_state.memory = mem

    st.metric("Last Applicant ID", mem.get("last_app_id") or "None")
    st.metric("Preferred City", mem.get("preferred_city") or "Ahmedabad")

    st.subheader("Looked-up Application IDs")
    st.write(mem.get("looked_up_app_ids") or ["None yet"])

    st.subheader("Last 5 Questions")
    last_qs = mem.get("last_5_questions") or []
    if last_qs:
        for idx, q in enumerate(last_qs, start=1):
            st.caption(f"{idx}. {q}")
    else:
        st.caption("No questions recorded yet.")

    st.divider()

    # Export chat session as app_session.json
    export_payload = {
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "app": "Sabarmati FinServe NBFC Field Officer Assistant",
        "memory": mem,
        "messages": st.session_state.messages,
    }
    st.download_button(
        label="⬇️ Download Chat (app_session.json)",
        data=json.dumps(export_payload, indent=2),
        file_name="app_session.json",
        mime="application/json",
        use_container_width=True,
    )

    if st.button("🗑️ Clear Chat & Memory", use_container_width=True):
        st.session_state.messages = []
        fresh_mem = {
            "looked_up_app_ids": [],
            "last_app_id": None,
            "preferred_city": "Ahmedabad",
            "last_5_questions": [],
        }
        save_memory(fresh_mem, MEMORY_JSON)
        st.session_state.memory = fresh_mem
        st.rerun()

# --- Main Chat Interface ---
st.title("🏦 Sabarmati FinServe NBFC — Field Officer Assistant")
st.caption("Intent-routed LLM assistant with persistent memory, loan lookup, EMI calculator, weather & RBI/NBFC news.")

# Render chat history using st.chat_message + st.expander per reply
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            intent_label = msg.get("intent", "unknown")
            t_calls = msg.get("tool_calls", [])
            with st.expander(f"🔧 Tool Calls & Intent ({intent_label} | {len(t_calls)} call(s))"):
                st.write(f"**Classified Intent:** `{intent_label}` — {msg.get('intent_reason', '')}")
                if msg.get("resolved_question") and msg["resolved_question"] != msg.get("original_question"):
                    st.info(f"Resolved reference: *{msg['resolved_question']}*")
                if t_calls:
                    st.json(t_calls)
                else:
                    st.write("No external tools called for this message.")

# Handle new chat input via st.chat_input
user_prompt = st.chat_input("Ask about a loan ID (e.g. A0042), EMI, city rain forecast, or RBI news...")

if user_prompt:
    # 1. Display and store user message
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    # 2. Run officer assistant turn
    with st.chat_message("assistant"):
        with st.spinner("Routing intent and running tools..."):
            try:
                client = get_client()
                turn_res = run_officer_turn(client, user_prompt, memory_path=MEMORY_JSON)
                reply_text = turn_res["answer"]
                intent_label = turn_res["intent"]
                intent_reason = turn_res["intent_reason"]
                t_calls = turn_res["tool_calls"]
                resolved_q = turn_res["resolved_question"]
                st.session_state.memory = turn_res["memory"]
            except Exception as exc:
                reply_text = f"Error: {exc}"
                intent_label = "error"
                intent_reason = str(exc)
                t_calls = []
                resolved_q = user_prompt

        st.markdown(reply_text)
        with st.expander(f"🔧 Tool Calls & Intent ({intent_label} | {len(t_calls)} call(s))"):
            st.write(f"**Classified Intent:** `{intent_label}` — {intent_reason}")
            if resolved_q != user_prompt:
                st.info(f"Resolved reference: *{resolved_q}*")
            if t_calls:
                st.json(t_calls)
            else:
                st.write("No external tools called for this message.")

    st.session_state.messages.append({
        "role": "assistant",
        "content": reply_text,
        "original_question": user_prompt,
        "resolved_question": resolved_q,
        "intent": intent_label,
        "intent_reason": intent_reason,
        "tool_calls": t_calls,
    })
    st.rerun()
