# Section A — Concept Application (M20-A1)

---

### S1. Food Delivery Recommendation Chatbot (Prompt Engineering vs RAG vs Fine-Tuning)

- **Prompt Engineering:** Works well for setting the chatbot's tone, formatting dish recommendations, and enforcing safety rules, but fails on its own here because daily menu availability across hundreds of partnered restaurants and individual user order histories cannot fit cleanly into a static system prompt without hitting token limits, high latency/cost, and stale data.
- **Fine-Tuning:** Good for teaching a model a specific response style or domain jargon, but falls short completely for real-time menu availability and user-specific order history because model weights are static after training; retraining every day for menu changes is expensive and risks hallucinations on out-of-date items.
- **RAG (Retrieval-Augmented Generation):** Directly retrieves today's live menu availability, the user's dietary restrictions, and recent order history from the database/vector store at query time and injects only relevant records into the prompt.
- **Recommended Approach:** **RAG + Prompt Engineering**. RAG supplies fresh, accurate per-user and per-restaurant context on every request, while Prompt Engineering structures how the model filters dietary constraints and formats dish suggestions cleanly.

---

### S2. LoRA vs Full Fine-Tuning Under 8 GB VRAM

- **What LoRA modifies:** Full fine-tuning updates every weight matrix $W_0 \in \mathbb{R}^{d \times k}$ in the 7B model. LoRA (Low-Rank Adaptation) freezes $W_0$ completely and adds two small trainable low-rank matrices $A \in \mathbb{R}^{r \times k}$ and $B \in \mathbb{R}^{d \times r}$ (where rank $r \ll \min(d, k)$, e.g. $r = 8$ or $16$) to targeted linear/attention layers, computing $W_0 x + \frac{\alpha}{r} B A x$.
- **Why it fits in 8 GB VRAM:** Memory during full fine-tuning is dominated by gradients and optimizer states (e.g., AdamW keeps 2 states per trainable parameter, easily requiring >50–80 GB for a 7B model). Because LoRA trains less than ~1% of the parameters, gradient and optimizer memory drops from tens of gigabytes to a few hundred megabytes—making training viable on an 8 GB GPU (especially when paired with 4-bit quantized base weights / QLoRA).
- **Trade-off accepted:** Since only low-rank adapters are trained, LoRA has lower expressive capacity than full fine-tuning on massive domain shifts (e.g., learning an entirely new language or heavy pretraining-style knowledge), and requires tuning hyperparameters like rank $r$, $\alpha$, and target modules.

---

### S3. Limitations of Fine-Tuning Exposed by Rare Complaints

1. **Closed-world / Long-tail Training Coverage Limitation:**
   - A fine-tuned classifier only learns patterns well-represented in the 6,000 training tickets and misclassifies rare or unseen situations like `"delivery partner was rude during a religious event"`.
   - **Remedy:** **Few-shot prompting in the system prompt** (or **RAG** retrieving escalation policy/edge-case examples) is more appropriate than immediate re-fine-tuning.
   - **Condition where valid:** Valid when the rare category appears infrequently and only a handful of examples or policy definitions exist; re-fine-tuning is only justified once enough labelled tickets (hundreds of examples) accumulate for that category.

2. **Static Knowledge & Costly Update Cycle (with Catastrophic Forgetting Risk):**
   - Updating a fine-tuned model whenever a new rare complaint type surfaces requires collecting labels, retraining, and redeploying—and fine-tuning on a tiny batch of new edge cases can degrade accuracy on common issues (wrong item, cold food).
   - **Remedy:** **Switching to RAG** (retrieving similar historical edge cases or support SOPs dynamically at inference time) is the more appropriate remedy.
   - **Condition where valid:** Valid when complaint handling rules/edge cases evolve over time, an external knowledge base of policies/resolved tickets can be maintained, and the latency budget allows a retrieval step before classification.

---

### S4. Perceive -> Think -> Act Loop Trace

**Customer message:** `"Order 2 portions of Masala Dosa from Saravana Bhavan for delivery at 7 PM tonight."`

1. **Perceive:**
   - Extracts structured entities and intent from the user prompt: `intent = place_order`, `item = "Masala Dosa"`, `quantity = 2`, `restaurant = "Saravana Bhavan"`, `requested_delivery_time = "19:00 today"`.
   - Also inspects user profile/session context for missing details (`delivery_address`, `payment_method`, `restaurant_branch`).

2. **Think:**
   - Identifies ambiguities that must be resolved before ordering:
     - Which branch of *Saravana Bhavan* serves the user's delivery address?
     - Is *Masala Dosa* currently in stock and open for the 7:00 PM slot?
     - Does prep + transit time allow delivery by 7:00 PM?
   - Plans tool sequence: verify restaurant/item availability first -> calculate delivery ETA -> confirm/place order only if valid.

3. **Act (Tool Call Order):**
   1. `check_restaurant_availability(restaurant="Saravana Bhavan", item="Masala Dosa", target_time="19:00")`
   2. `estimate_delivery_time(restaurant_id, user_address)`
   3. `place_order(restaurant_id, items=[{"name": "Masala Dosa", "qty": 2}], delivery_time="19:00", address=user_address)`

4. **If Saravana Bhavan is unavailable at 7 PM:**
   - The `check_restaurant_availability` observation returns `"unavailable at 19:00"` (e.g., busy slot or closed until 7:30 PM).
   - Instead of calling `place_order`, the loop cycles back to **Think**: check nearby South Indian restaurants or check the next open slot (e.g., 7:30 PM), then **Act** by querying alternatives or asking the user to confirm the new slot/restaurant.

---

### S5. Database MCP Server Design

- **Tools to expose:**
  1. `list_tables()` — returns approved analytics/support table names so the assistant knows the schema.
  2. `describe_table(table_name)` — returns column names and data types (excluding hidden/sensitive fields).
  3. `run_select_query(sql)` — executes validated read-only `SELECT` queries with a row limit (e.g., `LIMIT 100`).
- **Access level:** **Strictly read-only**. Granting read-write access would allow buggy LLM-generated SQL or prompt injection to alter order statuses, issue fraudulent credits, or delete records.
- **Realistic support question:** *"For order #FD4521, how many minutes was it delayed past the promised ETA, which restaurant prepared it, and which delivery partner handled the trip?"*
- **Safeguard against sensitive data leakage:**
  - Create dedicated **sanitized SQL views** (e.g., `v_support_orders`, `v_customers_safe`) that completely exclude `phone_number`, `email`, `saved_cards`, `upi_id`, and `address_exact`.
  - Enforce a SQL AST/keyword check + column allowlist in `run_select_query()` and apply a response-level PII scrubber before returning results to the LLM.

---

### S6. ReAct Pattern for Customer Support (`#FD4521`)

**User query:** *"My order #FD4521 was 40 minutes late and the food arrived cold. I want either a full refund or a significant discount on my next order."*

- **Cycle 1:**
  - **Reason:** Before approving a refund or discount, I must verify whether order `#FD4521` actually exists, its promised vs actual delivery timestamps, order amount, and customer history.
  - **Action:** `lookup_order_status(order_id="FD4521")`
  - **Observation:** `{"order_id": "FD4521", "promised_time": "19:35", "delivered_time": "20:15", "delay_mins": 40, "amount": 540, "status": "delivered"}`.

- **Cycle 2:**
  - **Reason:** A 40-minute delay with cold food is confirmed. Now I need to check the platform's refund/discount policy to see whether a full refund or a next-order discount is eligible for a 40-minute delay.
  - **Action:** `check_compensation_policy(order_id="FD4521", delay_mins=40, issue="cold_food")`
  - **Observation:** `{"full_refund_eligible": false, "reason": "Full refund requires >60 min delay or spoiled item", "approved_discount": "Rs. 200 voucher or 40% credit (Rs. 216) on next order"}`.

- **Cycle 3 (Resolution Action):**
  - **Reason:** Policy denies a full refund automatically but approves a Rs. 216 next-order credit. I should apply the approved discount and explain the resolution clearly.
  - **Action:** `apply_discount(order_id="FD4521", credit_amount=216, reason="40 min delay and cold food")`
  - **Observation:** `{"discount_applied": true, "voucher_code": "CARE216"}`.

- **Why separating Reasoning from Action is critical:**
  - Financial decisions (refunds, credits, vouchers) have direct monetary cost and cannot be easily reversed once sent to a customer. Separating **Reason** from **Action** forces the agent to verify facts from tools and check policy boundaries before firing state-changing APIs, prevents hallucinated promises, and leaves a clear audit log for support reviews.
