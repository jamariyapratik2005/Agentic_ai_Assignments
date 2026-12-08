import argparse
import collections
import csv
import json
import os
import re
import time
from google import genai
from google.genai import types

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MEMORY_FILE = os.path.join(BASE_DIR, "customer_memory.json")
SHORT_TERM_LOG = os.path.join(BASE_DIR, "short_term_log.txt")
CONTEXT_TEST_CSV = os.path.join(BASE_DIR, "context_memory_test.csv")

SERVICE_NAME = "GharKaSwad Tiffin Service"
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")


def get_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable not set. "
            "Run: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
        )
    return genai.Client(api_key=api_key)


class TiffinAgent:
    def __init__(self, customer: str = "meera", contextual_memory: bool = False):
        self.customer = customer.lower()
        self.contextual_memory = contextual_memory
        self.short_term_memory = collections.deque(maxlen=5)
        self.long_term_memory = self._load_long_term_memory()
        self.client = get_client()

    def _load_long_term_memory(self) -> dict:
        if os.path.exists(MEMORY_FILE):
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _save_long_term_memory(self) -> None:
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(self.long_term_memory, f, indent=2)

    def perceive(self, user_text: str) -> dict:
        """Extract meal_type, spice_level, and allergies from user message."""
        text_lower = user_text.lower()
        extracted = {}

        # Meal type
        if "jain" in text_lower:
            extracted["meal_type"] = "jain"
        elif "vegan" in text_lower:
            extracted["meal_type"] = "vegan"
        elif "non-veg" in text_lower or "chicken" in text_lower or "egg" in text_lower:
            extracted["meal_type"] = "non-veg"
        elif "veg" in text_lower or "vegetarian" in text_lower or "paneer" in text_lower or "dal" in text_lower:
            extracted["meal_type"] = "veg"

        # Spice level
        if "no spice" in text_lower or "mild" in text_lower or "less spicy" in text_lower or "low spice" in text_lower:
            extracted["spice_level"] = "mild"
        elif "extra spicy" in text_lower or "very spicy" in text_lower or "high spice" in text_lower or "spicy" in text_lower:
            extracted["spice_level"] = "spicy"
        elif "medium spice" in text_lower or "medium" in text_lower:
            extracted["spice_level"] = "medium"

        # Allergies
        allergies = []
        for allergen in ["peanut", "peanuts", "nut", "nuts", "dairy", "milk", "gluten", "mushroom", "soy"]:
            if allergen in text_lower:
                allergies.append(allergen)
        if allergies:
            extracted["allergies"] = sorted(set(allergies))

        return {
            "customer": self.customer,
            "user_text": user_text,
            "extracted": extracted,
        }

    def _select_memory_for_prompt(self, user_text: str) -> dict:
        """Return either full customer memory or only keyword-matching memory items."""
        cust_mem = self.long_term_memory.get(self.customer, {})
        if not self.contextual_memory:
            return cust_mem

        # Contextual memory: include only items that share a keyword with user_text
        msg_words = set(re.findall(r"[a-z]+", user_text.lower()))
        # Also treat "usual" / "order" / "tiffin" / "meal" as matching meal_type
        keyword_map = {
            "meal_type": {"meal", "veg", "jain", "vegan", "non", "food", "tiffin", "usual", "lunch", "dinner", "order"},
            "spice_level": {"spice", "spicy", "mild", "medium", "chilli", "usual", "taste"},
            "allergies": {"allergy", "allergic", "allergies", "peanut", "peanuts", "nut", "nuts", "dairy", "milk", "gluten", "safe", "usual"},
        }

        filtered = {}
        for key, value in cust_mem.items():
            val_words = set(re.findall(r"[a-z]+", str(value).lower()))
            key_words = set(key.lower().split("_")) | keyword_map.get(key, set())
            if msg_words & (val_words | key_words):
                filtered[key] = value
        return filtered

    def think(self, state: dict) -> tuple[str, int]:
        """Call Gemini API at temperature=0 using short-term + long-term memory."""
        selected_ltm = self._select_memory_for_prompt(state["user_text"])
        stm_list = list(self.short_term_memory)

        prompt = (
            f"You are a helpful tiffin assistant for {SERVICE_NAME}.\n"
            f"Customer: {self.customer}\n"
            f"Long-term customer preferences: {json.dumps(selected_ltm)}\n"
            f"Recent chat history (short-term memory): {json.dumps(stm_list)}\n"
            f"Current customer message: {state['user_text']}\n\n"
            f"Reply concisely in 1-2 sentences confirming the order or answering the query, "
            f"respecting any known preferences and allergies."
        )

        response = self.client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0),
        )
        return response.text.strip(), len(prompt)

    def act(self, reply: str) -> str:
        """Deliver response to the customer."""
        return reply

    def learn(self, state: dict, reply: str) -> None:
        """Update short-term memory deque and persist long-term customer_memory.json."""
        self.short_term_memory.append({
            "user": state["user_text"],
            "agent": reply,
        })

        extracted = state["extracted"]
        if extracted:
            cust_mem = self.long_term_memory.setdefault(
                self.customer,
                {"meal_type": None, "spice_level": None, "allergies": []},
            )
            if "meal_type" in extracted:
                cust_mem["meal_type"] = extracted["meal_type"]
            if "spice_level" in extracted:
                cust_mem["spice_level"] = extracted["spice_level"]
            if "allergies" in extracted:
                existing = set(cust_mem.get("allergies", []))
                cust_mem["allergies"] = sorted(existing | set(extracted["allergies"]))
            self._save_long_term_memory()

    def run_turn(self, user_text: str) -> tuple[str, int]:
        """Execute perceive -> think -> act -> learn for a single turn."""
        state = self.perceive(user_text)
        reply, prompt_chars = self.think(state)
        output = self.act(reply)
        self.learn(state, output)
        return output, prompt_chars


def run_short_term_demo():
    """Task 3: Run a scripted 7-message chat and log deque(maxlen=5) after every turn."""
    agent = TiffinAgent(customer="demo_user", contextual_memory=False)
    messages = [
        "Hi, I want to start a daily lunch tiffin.",
        "I prefer veg meals only.",
        "Please keep the spice level mild.",
        "Also, I am allergic to peanuts.",
        "Can you deliver around 1 PM to B-302?",
        "What is on today's menu?",
        "Great, confirm my order for today.",
    ]

    with open(SHORT_TERM_LOG, "w", encoding="utf-8") as f:
        for i, msg in enumerate(messages, start=1):
            reply, _ = agent.run_turn(msg)
            f.write(f"=== Turn {i} ===\n")
            f.write(f"User: {msg}\n")
            f.write(f"Agent: {reply}\n")
            f.write(f"Short-term memory (len={len(agent.short_term_memory)}/5):\n")
            for idx, item in enumerate(agent.short_term_memory, start=1):
                f.write(f"  {idx}. User: {item['user']} | Agent: {item['agent']}\n")
            f.write("\n")
            print(f"[Short-Term Turn {i}/7] Done")
            time.sleep(4)

    print(f"Saved short-term memory log to {SHORT_TERM_LOG}")


def run_context_memory_test():
    """Task 2: Test 5 queries comparing full memory vs contextual memory."""
    queries = [
        "Send my usual",
        "Is today's curry spicy?",
        "Does the dessert contain peanuts?",
        "What time do you deliver on Sundays?",
        "Book a veg tiffin for dinner",
    ]

    full_agent = TiffinAgent(customer="meera", contextual_memory=False)
    ctx_agent = TiffinAgent(customer="meera", contextual_memory=True)

    rows = []
    for i, q in enumerate(queries, start=1):
        full_ans, full_chars = full_agent.run_turn(q)
        time.sleep(4)
        ctx_ans, ctx_chars = ctx_agent.run_turn(q)
        time.sleep(4)

        rows.append({
            "query": q,
            "full_memory_prompt_chars": full_chars,
            "full_memory_answer": full_ans,
            "contextual_memory_prompt_chars": ctx_chars,
            "contextual_memory_answer": ctx_ans,
        })
        print(f"[Context Test {i}/5] Done: full={full_chars} chars, contextual={ctx_chars} chars")

    with open(CONTEXT_TEST_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "query",
                "full_memory_prompt_chars",
                "full_memory_answer",
                "contextual_memory_prompt_chars",
                "contextual_memory_answer",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved contextual memory test to {CONTEXT_TEST_CSV}")


def main():
    parser = argparse.ArgumentParser(description="GharKaSwad Tiffin Service Agent")
    parser.add_argument("--customer", type=str, default="meera", help="Customer name")
    parser.add_argument("--message", type=str, help="Single message to process")
    parser.add_argument("--contextual", action="store_true", help="Enable contextual memory filtering")
    parser.add_argument("--run-short-term", action="store_true", help="Run 7-message short-term memory demo")
    parser.add_argument("--run-context-test", action="store_true", help="Run 5-query contextual memory comparison")
    args = parser.parse_args()

    if args.run_short_term:
        run_short_term_demo()
    elif args.run_context_test:
        run_context_memory_test()
    elif args.message:
        agent = TiffinAgent(customer=args.customer, contextual_memory=args.contextual)
        reply, prompt_chars = agent.run_turn(args.message)
        print(f"Customer: {args.customer}")
        print(f"Message: {args.message}")
        print(f"Reply: {reply}")
        print(f"Prompt Chars: {prompt_chars}")
        print(f"Updated Memory: {json.dumps(agent.long_term_memory.get(args.customer.lower(), {}))}")
    else:
        print("Pass --message, --run-short-term, or --run-context-test.")


if __name__ == "__main__":
    main()
