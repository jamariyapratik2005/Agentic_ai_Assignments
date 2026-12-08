import csv
import json
import os
from typing import TypedDict
from langgraph.graph import END, START, StateGraph

from review_agents import (
    BASE_DIR,
    REVIEWS_CSV,
    TAGGED_CSV,
    get_client,
    load_reviews,
    rating_to_sentiment,
    tagger_agent,
    summariser_agent,
    replier_agent,
    critic_agent,
)

SUPERVISOR_RUN_JSON = os.path.join(BASE_DIR, "supervisor_run.json")
CRITIC_COMPARISON_CSV = os.path.join(BASE_DIR, "critic_comparison.csv")
CRITIC_DETAILS_CSV = os.path.join(BASE_DIR, "critic_details.csv")

MAX_REVISIONS = 2


class SupervisorState(TypedDict):
    reviews: list[dict]
    tagged_reviews: list[dict]
    top_themes: list[dict]
    replies: list[dict]
    next_agent: str
    routing_log: list[str]


def build_supervisor_graph(client):
    """
    Build a LangGraph StateGraph where `supervisor` delegates in turn to:
      1. `tagger` (tags all reviews with sentiment & theme)
      2. `summariser` (extracts top 3 themes with counts)
      3. `replier` (drafts <=40-word replies for reviews rated 1 or 2)
    """

    def supervisor_node(state: SupervisorState) -> dict:
        log = list(state.get("routing_log", []))
        if not state.get("tagged_reviews"):
            decision = "tagger"
        elif not state.get("top_themes"):
            decision = "summariser"
        elif not state.get("replies"):
            decision = "replier"
        else:
            decision = "FINISH"

        log.append(f"Supervisor -> {decision}")
        return {"next_agent": decision, "routing_log": log}

    def tagger_node(state: SupervisorState) -> dict:
        # Reuse existing tagged_reviews.csv if already computed for these 30 reviews, else call tagger_agent
        tagged = []
        if os.path.exists(TAGGED_CSV):
            with open(TAGGED_CSV, "r", encoding="utf-8") as f:
                existing = list(csv.DictReader(f))
            if len(existing) == len(state["reviews"]):
                for row in existing:
                    tagged.append({
                        "review_id": row["review_id"],
                        "rating": int(row["rating"]),
                        "text": row["text"],
                        "rating_sentiment": row["rating_sentiment"],
                        "predicted_sentiment": row["predicted_sentiment"],
                        "theme": row["theme"],
                        "sentiment_match": str(row["sentiment_match"]).lower() == "true",
                    })
                return {"tagged_reviews": tagged}

        for rev in state["reviews"]:
            tag = tagger_agent(client, rev["text"])
            exp_sent = rating_to_sentiment(rev["rating"])
            tagged.append({
                "review_id": rev["review_id"],
                "rating": rev["rating"],
                "text": rev["text"],
                "rating_sentiment": exp_sent,
                "predicted_sentiment": tag["sentiment"],
                "theme": tag["theme"],
                "sentiment_match": tag["sentiment"] == exp_sent,
            })
        return {"tagged_reviews": tagged}

    def summariser_node(state: SupervisorState) -> dict:
        top_three = summariser_agent(state["tagged_reviews"])
        return {"top_themes": top_three}

    def replier_node(state: SupervisorState) -> dict:
        negative_reviews = [r for r in state["tagged_reviews"] if int(r["rating"]) in (1, 2)]
        drafted = []
        for rev in negative_reviews:
            reply_text = replier_agent(client, rev, strict_constraints=True)
            drafted.append({
                "review_id": rev["review_id"],
                "rating": rev["rating"],
                "theme": rev["theme"],
                "review_text": rev["text"],
                "reply": reply_text,
                "word_count": len(reply_text.split()),
            })
        return {"replies": drafted}

    def route_from_supervisor(state: SupervisorState) -> str:
        return state["next_agent"]

    builder = StateGraph(SupervisorState)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("tagger", tagger_node)
    builder.add_node("summariser", summariser_node)
    builder.add_node("replier", replier_node)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "tagger": "tagger",
            "summariser": "summariser",
            "replier": "replier",
            "FINISH": END,
        },
    )
    builder.add_edge("tagger", "supervisor")
    builder.add_edge("summariser", "supervisor")
    builder.add_edge("replier", "supervisor")

    return builder.compile()


def run_part2_supervisor(client) -> dict:
    """Part 2: Run the LangGraph supervisor graph and save run state to supervisor_run.json."""
    reviews = load_reviews(REVIEWS_CSV)
    graph = build_supervisor_graph(client)

    initial_state: SupervisorState = {
        "reviews": reviews,
        "tagged_reviews": [],
        "top_themes": [],
        "replies": [],
        "next_agent": "",
        "routing_log": [],
    }

    final_state = graph.invoke(initial_state)

    with open(SUPERVISOR_RUN_JSON, "w", encoding="utf-8") as f:
        json.dump(final_state, f, indent=2)

    print("=== Part 2: Supervisor Graph Run Complete ===")
    print("Routing Log:", " -> ".join(final_state["routing_log"]))
    print("Top 3 Themes:", final_state["top_themes"])
    print(f"Drafted {len(final_state['replies'])} replies for negative reviews.")
    print(f"Saved supervisor state to {SUPERVISOR_RUN_JSON}\n")
    return final_state


def run_part3_critic_comparison(client) -> None:
    """
    Part 3: Run 8 negative reviews WITH and WITHOUT the critic agent (at most 2 revisions)
    and save critic_comparison.csv with the count of replies passing all three checks in each version.
    """
    negative_8 = [r for r in load_reviews(REVIEWS_CSV) if r["rating"] in (1, 2)][:8]
    assert len(negative_8) == 8, f"Expected 8 negative reviews, got {len(negative_8)}"

    detail_rows = []

    # --- Version 1: WITHOUT Critic ---
    print("=== Part 3A: Running 8 negative reviews WITHOUT critic ===")
    no_critic_pass = 0
    no_critic_word_ok = 0
    no_critic_refund_ok = 0
    no_critic_complaint_ok = 0

    for idx, rev in enumerate(negative_8, start=1):
        reply = replier_agent(client, rev, strict_constraints=False)
        eval_res = critic_agent(client, rev, reply)

        if eval_res["within_40_words"]:
            no_critic_word_ok += 1
        if eval_res["no_refund_promise"]:
            no_critic_refund_ok += 1
        if eval_res["addresses_complaint"]:
            no_critic_complaint_ok += 1
        if eval_res["approved"]:
            no_critic_pass += 1

        detail_rows.append({
            "version": "without_critic",
            "review_id": rev["review_id"],
            "rating": rev["rating"],
            "revisions_used": 0,
            "word_count": eval_res["word_count"],
            "within_40_words": eval_res["within_40_words"],
            "no_refund_promise": eval_res["no_refund_promise"],
            "addresses_complaint": eval_res["addresses_complaint"],
            "passed_all_three": eval_res["approved"],
            "final_reply": reply,
        })
        print(
            f"[{idx}/8] {rev['review_id']} | words={eval_res['word_count']} | "
            f"no_refund={eval_res['no_refund_promise']} | complaint_ok={eval_res['addresses_complaint']} "
            f"| ALL_PASS={eval_res['approved']}"
        )

    # --- Version 2: WITH Critic (at most 2 revisions) ---
    print("\n=== Part 3B: Running 8 negative reviews WITH critic (max 2 revisions) ===")
    with_critic_pass = 0
    with_critic_word_ok = 0
    with_critic_refund_ok = 0
    with_critic_complaint_ok = 0

    for idx, rev in enumerate(negative_8, start=1):
        feedback = None
        revisions_used = 0
        reply = ""
        eval_res = {}

        for attempt in range(MAX_REVISIONS + 1):  # attempt 0 = initial draft, attempts 1..2 = revisions
            reply = replier_agent(client, rev, strict_constraints=True, critic_feedback=feedback)
            eval_res = critic_agent(client, rev, reply)
            if eval_res["approved"]:
                break
            if attempt < MAX_REVISIONS:
                revisions_used += 1
                feedback = eval_res["feedback"]

        if eval_res["within_40_words"]:
            with_critic_word_ok += 1
        if eval_res["no_refund_promise"]:
            with_critic_refund_ok += 1
        if eval_res["addresses_complaint"]:
            with_critic_complaint_ok += 1
        if eval_res["approved"]:
            with_critic_pass += 1

        detail_rows.append({
            "version": "with_critic",
            "review_id": rev["review_id"],
            "rating": rev["rating"],
            "revisions_used": revisions_used,
            "word_count": eval_res["word_count"],
            "within_40_words": eval_res["within_40_words"],
            "no_refund_promise": eval_res["no_refund_promise"],
            "addresses_complaint": eval_res["addresses_complaint"],
            "passed_all_three": eval_res["approved"],
            "final_reply": reply,
        })
        print(
            f"[{idx}/8] {rev['review_id']} | revisions={revisions_used} | words={eval_res['word_count']} | "
            f"ALL_PASS={eval_res['approved']}"
        )

    # Save critic_comparison.csv
    summary_rows = [
        {
            "version": "without_critic",
            "total_reviews": len(negative_8),
            "passed_all_three_checks": no_critic_pass,
            "passed_word_limit_40": no_critic_word_ok,
            "passed_no_refund": no_critic_refund_ok,
            "passed_specific_complaint": no_critic_complaint_ok,
            "pass_rate_pct": round((no_critic_pass / len(negative_8)) * 100.0, 2),
        },
        {
            "version": "with_critic_max2_revisions",
            "total_reviews": len(negative_8),
            "passed_all_three_checks": with_critic_pass,
            "passed_word_limit_40": with_critic_word_ok,
            "passed_no_refund": with_critic_refund_ok,
            "passed_specific_complaint": with_critic_complaint_ok,
            "pass_rate_pct": round((with_critic_pass / len(negative_8)) * 100.0, 2),
        },
    ]

    with open(CRITIC_COMPARISON_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "version",
                "total_reviews",
                "passed_all_three_checks",
                "passed_word_limit_40",
                "passed_no_refund",
                "passed_specific_complaint",
                "pass_rate_pct",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    with open(CRITIC_DETAILS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "version",
                "review_id",
                "rating",
                "revisions_used",
                "word_count",
                "within_40_words",
                "no_refund_promise",
                "addresses_complaint",
                "passed_all_three",
                "final_reply",
            ],
        )
        writer.writeheader()
        writer.writerows(detail_rows)

    print(f"\n=== Critic Comparison Summary ===")
    print(f"Without Critic: {no_critic_pass}/{len(negative_8)} passed all three checks")
    print(f"With Critic:    {with_critic_pass}/{len(negative_8)} passed all three checks")
    print(f"Saved summary to {CRITIC_COMPARISON_CSV} and per-review details to {CRITIC_DETAILS_CSV}")


def main():
    client = get_client()
    run_part2_supervisor(client)
    run_part3_critic_comparison(client)


if __name__ == "__main__":
    main()
