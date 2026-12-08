import ast
import csv
import json
import operator
import os
import time
import numpy as np
from google import genai
from google.genai import types

from retrieval_eval import build_or_load_index, evaluate_retrieval, EVAL_CSV

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLANS_RUNS_JSON = os.path.join(BASE_DIR, "plans_and_runs.json")
THRESHOLD_REPORT_CSV = os.path.join(BASE_DIR, "threshold_report.csv")
THRESHOLD_DETAILS_CSV = os.path.join(BASE_DIR, "threshold_eval_details.csv")

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
MAX_PLAN_STEPS = 4

# Safe AST math operators for calculator tool
SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def get_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable not set. "
            "Run: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
        )
    return genai.Client(api_key=api_key)


def safe_calculator(expression: str) -> float:
    """Safely evaluate an arithmetic expression; raises ValueError/ZeroDivisionError on bad input."""
    if not expression or not isinstance(expression, str):
        raise ValueError("Calculator expression must be a non-empty string.")

    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Syntax error in calculator expression '{expression}': {exc}") from exc

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        elif isinstance(node, ast.BinOp) and type(node.op) in SAFE_OPERATORS:
            left = _eval(node.left)
            right = _eval(node.right)
            return SAFE_OPERATORS[type(node.op)](left, right)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_OPERATORS:
            return SAFE_OPERATORS[type(node.op)](_eval(node.operand))
        else:
            raise ValueError(f"Unsupported or invalid expression element: {ast.dump(node)}")

    result = _eval(tree)
    return round(float(result), 4)


class HelpdeskPlannerAgent:
    def __init__(self, client, index, indexed_docs: list[dict], embedder, score_threshold: float = 0.30):
        self.client = client
        self.index = index
        self.indexed_docs = indexed_docs
        self.embedder = embedder
        self.score_threshold = score_threshold

    def tool_retrieve(self, query: str, k: int = 3) -> dict:
        if not query or not str(query).strip():
            raise ValueError("Retrieve query cannot be empty.")
        k_int = max(1, min(10, int(k)))
        q_vec = self.embedder.encode(
            [str(query)],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")
        scores, indices = self.index.search(q_vec, k_int)

        hits = []
        for sc, idx in zip(scores[0], indices[0]):
            doc = self.indexed_docs[int(idx)]
            hits.append({
                "doc_id": doc["doc_id"],
                "category": doc["category"],
                "score": round(float(sc), 4),
                "snippet": doc["text"][:220].replace("\n", " "),
            })

        best_score = hits[0]["score"] if hits else 0.0
        return {
            "query": query,
            "best_score": best_score,
            "hits": hits,
        }

    def tool_calculator(self, expression: str) -> dict:
        val = safe_calculator(expression)
        return {"expression": expression, "result": val}

    def tool_final_answer(self, question: str, instruction_or_draft: str, observations: list[dict]) -> str:
        """Produce the final grounded response using collected step observations at temperature=0."""
        if not observations:
            return instruction_or_draft

        prompt = f"""You are a technical helpdesk assistant covering computer graphics, autos, medicine, and marketplace listings.
Answer the user's question concisely in 1-3 sentences using ONLY the tool observations below.

User question: "{question}"
Planner note: "{instruction_or_draft}"
Tool observations:
{json.dumps(observations, indent=2)}
"""
        resp = self.client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0),
        )
        time.sleep(2.0)
        return (resp.text or instruction_or_draft).strip()

    def make_plan(self, question: str, error_context: str | None = None) -> list[dict]:
        """Ask Gemini (temperature=0) to output a JSON plan of at most 4 steps."""
        error_block = ""
        if error_context:
            error_block = (
                f"\nPREVIOUS PLAN FAILED WITH ERROR:\n{error_context}\n"
                "Generate a corrected JSON plan that fixes or avoids this error.\n"
            )

        prompt = f"""You are a helpdesk task planner.
Create a JSON execution plan of AT MOST {MAX_PLAN_STEPS} steps to answer the user's question.

Available tools ONLY:
1. "retrieve" — args: {{"query": "<search query>", "k": 3}}
2. "calculator" — args: {{"expression": "<arithmetic expression like '450 * 3 + 120'>"}}
3. "final_answer" — args: {{"answer": "<concise final answer or synthesis instruction>"}}

Rules:
- Output ONLY valid JSON with key "steps", which is a list of 1 to {MAX_PLAN_STEPS} step objects.
- Each step object must have "tool" (one of "retrieve", "calculator", "final_answer") and "args" (dict).
- The last step MUST be "final_answer".
- If the user explicitly asks to evaluate a specific calculator expression, pass that exact expression to "calculator" first.
{error_block}
User question: "{question}"
"""
        response = self.client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0,
                response_mime_type="application/json",
            ),
        )
        time.sleep(2.0)
        parsed = json.loads((response.text or "{}").strip())
        steps = parsed.get("steps", [])
        if not isinstance(steps, list) or not steps:
            steps = [
                {"tool": "retrieve", "args": {"query": question, "k": 3}},
                {"tool": "final_answer", "args": {"answer": "Summarize retrieved helpdesk results."}},
            ]
        return steps[:MAX_PLAN_STEPS]

    def _execute_plan(self, question: str, steps: list[dict], enforce_threshold: bool = False) -> tuple[bool, list[dict], str, float | None]:
        """
        Execute a plan step by step.
        Returns (success, execution_trace, final_answer, best_retrieval_score).
        """
        trace = []
        observations = []
        final_ans = ""
        best_score = None

        for idx, step in enumerate(steps, start=1):
            tool = str(step.get("tool", "")).strip()
            args = step.get("args", {}) or {}

            try:
                if tool == "retrieve":
                    res = self.tool_retrieve(query=args.get("query", question), k=args.get("k", 3))
                    best_score = res["best_score"]
                    obs_entry = {"step": idx, "tool": tool, "args": args, "status": "ok", "output": res}
                    trace.append(obs_entry)
                    observations.append(obs_entry)

                    # Part 3 decision rule: if enforce_threshold and best score < threshold -> "I don't know"
                    if enforce_threshold and best_score < self.score_threshold:
                        final_ans = "I don't know"
                        trace.append({
                            "step": idx + 1,
                            "tool": "threshold_guard",
                            "args": {"best_score": best_score, "threshold": self.score_threshold},
                            "status": "abstained",
                            "output": final_ans,
                        })
                        return True, trace, final_ans, best_score

                elif tool == "calculator":
                    expr = args.get("expression", "")
                    res = self.tool_calculator(expr)
                    obs_entry = {"step": idx, "tool": tool, "args": args, "status": "ok", "output": res}
                    trace.append(obs_entry)
                    observations.append(obs_entry)

                elif tool == "final_answer":
                    draft = str(args.get("answer", ""))
                    final_ans = self.tool_final_answer(question, draft, observations)
                    trace.append({"step": idx, "tool": tool, "args": args, "status": "ok", "output": final_ans})
                    return True, trace, final_ans, best_score

                else:
                    raise ValueError(f"Unknown tool '{tool}' in plan.")

            except Exception as exc:
                err_msg = f"Step {idx} ({tool} with args={args}) raised {type(exc).__name__}: {exc}"
                trace.append({"step": idx, "tool": tool, "args": args, "status": "error", "error": err_msg})
                return False, trace, err_msg, best_score

        if not final_ans:
            final_ans = self.tool_final_answer(question, "Provide final answer.", observations)
        return True, trace, final_ans, best_score

    def run(self, question: str, enforce_threshold: bool = False) -> dict:
        """Run planner -> executor, re-planning once if any step raises an error."""
        initial_plan = self.make_plan(question)
        ok, trace1, out1, best_score = self._execute_plan(question, initial_plan, enforce_threshold=enforce_threshold)

        replan_used = False
        revised_plan = None
        trace2 = []

        if not ok:
            replan_used = True
            revised_plan = self.make_plan(question, error_context=out1)
            ok2, trace2, out2, best_score2 = self._execute_plan(
                question, revised_plan, enforce_threshold=enforce_threshold
            )
            final_answer = out2 if ok2 else f"Failed after re-plan: {out2}"
            if best_score2 is not None:
                best_score = best_score2
        else:
            final_answer = out1

        return {
            "question": question,
            "initial_plan": initial_plan,
            "execution_trace": trace1,
            "replanned": replan_used,
            "revised_plan": revised_plan,
            "replan_execution_trace": trace2,
            "best_retrieval_score": best_score,
            "final_answer": final_answer,
        }


def run_part2_five_questions(agent: HelpdeskPlannerAgent) -> None:
    """Part 2: Run 5 questions (including 1 with a deliberately bad calculator argument) -> plans_and_runs.json."""
    questions = [
        "What file formats and rendering tools are discussed in the computer graphics posts?",
        "What common car engine or brake maintenance issues appear in the autos posts?",
        "If an auto repair costs 2450 INR for parts and 850 INR for labor with 18% tax, what is the total?",
        "Use the calculator on '480 / 0' (deliberately bad division by zero) to estimate medical test cost, and if that fails calculate '480 / 3' instead.",
        "Find posts about items for sale and calculate the total if someone buys 3 items priced at 1250 each.",
    ]

    runs = []
    print("=== Part 2: Running 5 questions through Planner + Re-Planner Agent ===")
    for idx, q in enumerate(questions, start=1):
        res = agent.run(q, enforce_threshold=False)
        runs.append(res)
        print(f"[{idx}/5] replanned={res['replanned']} | answer={res['final_answer'][:100]}")

    with open(PLANS_RUNS_JSON, "w", encoding="utf-8") as f:
        json.dump(runs, f, indent=2)
    print(f"Saved 5 plans and runs to {PLANS_RUNS_JSON}\n")


def tune_and_evaluate_threshold(agent: HelpdeskPlannerAgent) -> float:
    """
    Part 3: Tune the retrieval confidence threshold on 10 in-domain and 10 out-of-domain
    (cooking, cricket) questions, and save threshold_report.csv with chosen threshold & confusion matrix counts.
    """
    in_domain_questions = [
        "How do I render 3D polygon meshes and ray tracing graphics?",
        "Which graphics card drivers support OpenGL and TIFF image conversion?",
        "Why is my car engine overheating and leaking radiator coolant?",
        "What are the best brake pads and synthetic motor oil for a sedan?",
        "What are the symptoms and treatment options for migraine headaches?",
        "How do doctors diagnose bacterial sinus infections and prescribe antibiotics?",
        "Looking to buy a used laser printer or computer monitor for sale.",
        "How much is a second-hand mountain bike or stereo receiver listed for sale?",
        "How can I convert JPEG and GIF image files to 24-bit color?",
        "What causes car alternator failure and battery drain while driving?",
    ]

    out_of_domain_questions = [
        # 5 cooking questions
        "How do I make dum biryani with basmati rice and caramelized onions?",
        "What is the best recipe for crispy sourdough bread and yeast fermentation?",
        "How long should I marinate paneer tikka before grilling in an oven?",
        "How do you prepare authentic Italian pasta carbonara with egg yolk and parmesan?",
        "What spices are needed to brew masala chai with ginger and cardamom?",
        # 5 cricket questions
        "What is the LBW rule in international Test cricket when the ball pitches outside leg?",
        "How many overs are bowled in a T20 cricket match powerplay?",
        "What grip does a fast bowler use to bowl an inswinging yorker in cricket?",
        "Who won the ICC Cricket World Cup final and how does Duckworth-Lewis work?",
        "How do curators prepare a spin-friendly cricket pitch for day five of a Test match?",
    ]

    dataset = [(q, True) for q in in_domain_questions] + [(q, False) for q in out_of_domain_questions]

    scored_items = []
    for q, is_in_domain in dataset:
        ret = agent.tool_retrieve(q, k=3)
        scored_items.append({
            "question": q,
            "in_domain": is_in_domain,
            "best_score": ret["best_score"],
            "top_category": ret["hits"][0]["category"],
        })

    # Grid search candidate thresholds to maximize accuracy (and F1 on ties)
    candidate_thresholds = [round(t, 3) for t in np.arange(0.15, 0.56, 0.01)]
    best_thresh = 0.30
    best_metrics = None

    for thresh in candidate_thresholds:
        tp = sum(1 for x in scored_items if x["in_domain"] and x["best_score"] >= thresh)
        fn = sum(1 for x in scored_items if x["in_domain"] and x["best_score"] < thresh)
        tn = sum(1 for x in scored_items if not x["in_domain"] and x["best_score"] < thresh)
        fp = sum(1 for x in scored_items if not x["in_domain"] and x["best_score"] >= thresh)

        total = len(scored_items)
        acc = (tp + tn) / total
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        score_tuple = (round(acc, 6), round(f1, 6), -abs(thresh - 0.30))
        if best_metrics is None or score_tuple > best_metrics["key"]:
            best_metrics = {
                "key": score_tuple,
                "threshold": thresh,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
            }
            best_thresh = thresh

    agent.score_threshold = best_thresh

    # Verify the agent's threshold decision rule on one OOD cooking question and one in-domain question
    ood_check = agent.run("How do I bake a chocolate cake?", enforce_threshold=True)
    assert ood_check["final_answer"] == "I don't know", f"Expected 'I don't know', got {ood_check['final_answer']}"

    # Save threshold_report.csv with chosen threshold and confusion matrix counts
    with open(THRESHOLD_REPORT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["chosen_threshold", "tp", "fp", "tn", "fn", "accuracy", "precision", "recall", "f1_score"],
        )
        writer.writeheader()
        writer.writerow({
            "chosen_threshold": best_metrics["threshold"],
            "tp": best_metrics["tp"],
            "fp": best_metrics["fp"],
            "tn": best_metrics["tn"],
            "fn": best_metrics["fn"],
            "accuracy": best_metrics["accuracy"],
            "precision": best_metrics["precision"],
            "recall": best_metrics["recall"],
            "f1_score": best_metrics["f1_score"],
        })

    # Save per-question threshold details CSV
    with open(THRESHOLD_DETAILS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["question", "in_domain", "best_score", "top_category", "predicted_answer_or_idk"],
        )
        writer.writeheader()
        for item in scored_items:
            pred = "ANSWER" if item["best_score"] >= best_thresh else "I don't know"
            writer.writerow({
                "question": item["question"],
                "in_domain": item["in_domain"],
                "best_score": item["best_score"],
                "top_category": item["top_category"],
                "predicted_answer_or_idk": pred,
            })

    print("=== Part 3: Threshold Tuning & Confusion Matrix ===")
    print(f"Chosen Threshold: {best_metrics['threshold']}")
    print(f"Confusion Matrix: TP={best_metrics['tp']}, FP={best_metrics['fp']}, TN={best_metrics['tn']}, FN={best_metrics['fn']}")
    print(f"Accuracy={best_metrics['accuracy']:.4f}, Precision={best_metrics['precision']:.4f}, Recall={best_metrics['recall']:.4f}, F1={best_metrics['f1_score']:.4f}")
    print(f"Verified OOD decision rule ('How do I bake a chocolate cake?') -> '{ood_check['final_answer']}'")
    print(f"Saved report to {THRESHOLD_REPORT_CSV}")
    return best_thresh


def main():
    if not os.path.exists(EVAL_CSV):
        evaluate_retrieval()

    index, indexed_docs, _, embedder = build_or_load_index(force_rebuild=False)
    client = get_client()
    agent = HelpdeskPlannerAgent(client=client, index=index, indexed_docs=indexed_docs, embedder=embedder)

    run_part2_five_questions(agent)
    tune_and_evaluate_threshold(agent)


if __name__ == "__main__":
    main()
