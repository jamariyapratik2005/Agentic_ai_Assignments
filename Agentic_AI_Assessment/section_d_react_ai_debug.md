# Section D — AI-Augmented Learning (M20-A1)

---

### 1. Exact Prompt Given to the AI Tool
> "Write a Python program implementing a simplified ReAct (Reason + Action) loop for a food delivery customer support agent. Include two callable tools `lookup_order_status(order_id)` and `check_refund_eligibility(order_id)`, run at least two Reason -> Action -> Observation cycles printing Thought, Action, and Observation clearly, and handle the case where a tool returns an error or not-found result."

---

### 2. AI's Original Code & Corrected Version
- **AI Original Code:** [section_d_ai_original.py](section_d_ai_original.py)
- **Corrected Version:** [section_d_corrected.py](section_d_corrected.py)

---

### 3. What Was Changed and Why (3–4 Line Note)
In the AI's original version, `run_react_support()` ignores the `"error"` dictionary returned by `lookup_order_status("FD9999")` in Cycle 1 and blindly calls `check_refund_eligibility("FD9999")`, which crashes with a `KeyError` when indexing `ORDERS_DB[order_id]`. In the corrected version, Cycle 2 inspects `Observation 1` for `"error"` / `found=False`, adapts its Thought and Action to request order verification instead of calling `check_refund_eligibility`, and guards `check_refund_eligibility()` against missing keys as well. This ensures an unknown order ID produces a helpful recovery response instead of crashing.
