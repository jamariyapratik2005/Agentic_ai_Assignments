import csv
import json
import os
import re
import time
from collections import Counter
from google import genai
from google.genai import types

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REVIEWS_CSV = os.path.join(BASE_DIR, "cafe_reviews.csv")
TAGGED_CSV = os.path.join(BASE_DIR, "tagged_reviews.csv")

CAFE_NAME = "Sabarmati Brew & Roastery"
MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

ALLOWED_SENTIMENTS = {"positive", "neutral", "negative"}
ALLOWED_THEMES = {
    "coffee_and_food",
    "service_speed",
    "ambience_and_seating",
    "pricing_and_value",
    "cleanliness_and_wifi",
}

REFUND_PATTERN = re.compile(
    r"\b(refund|refunds|refunded|refunding|money\s*back|reimburse|reimbursement|full\s*credit)\b",
    re.IGNORECASE,
)


def get_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY environment variable not set. "
            "Run: set GEMINI_API_KEY=your_key (Windows) or export GEMINI_API_KEY=your_key (Linux/Mac)."
        )
    return genai.Client(api_key=api_key)


def rating_to_sentiment(rating: int) -> str:
    """Deterministic rating-based sentiment label: 1-2 negative, 3 neutral, 4-5 positive."""
    r = int(rating)
    if r <= 2:
        return "negative"
    elif r == 3:
        return "neutral"
    else:
        return "positive"


def load_reviews(csv_path: str = REVIEWS_CSV) -> list[dict]:
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = []
        for row in csv.DictReader(f):
            rows.append({
                "review_id": row["review_id"].strip(),
                "rating": int(row["rating"]),
                "text": row["text"].strip(),
            })
        return rows


def tagger_agent(client, review_text: str) -> dict:
    """
    LLM tagger agent (temperature=0) returning JSON with 'sentiment' and 'theme'.
    """
    prompt = f"""You are a customer review classifier for {CAFE_NAME} in Ahmedabad.
Classify the review below into:
1. "sentiment": strictly one of ["positive", "neutral", "negative"]
   - Use "neutral" if the review is mixed (both pros and cons) or average/decent.
   - Use "negative" if the review is mainly a complaint or dissatisfaction.
   - Use "positive" if the review is clearly satisfied or praising.
2. "theme": strictly one of ["coffee_and_food", "service_speed", "ambience_and_seating", "pricing_and_value", "cleanliness_and_wifi"]

Review text: "{review_text}"

Return ONLY valid JSON with exact keys "sentiment" and "theme".
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
        ),
    )
    time.sleep(1.5)
    parsed = json.loads((response.text or "{}").strip())

    sentiment = str(parsed.get("sentiment", "neutral")).strip().lower()
    if sentiment not in ALLOWED_SENTIMENTS:
        sentiment = "neutral"

    theme = str(parsed.get("theme", "coffee_and_food")).strip().lower()
    if theme not in ALLOWED_THEMES:
        theme = "coffee_and_food"

    return {"sentiment": sentiment, "theme": theme}


def summariser_agent(tagged_reviews: list[dict]) -> list[dict]:
    """Return the top three themes with their review counts."""
    counts = Counter(r["theme"] for r in tagged_reviews)
    top_three = counts.most_common(3)
    return [{"theme": theme, "count": count} for theme, count in top_three]


def replier_agent(
    client,
    review: dict,
    strict_constraints: bool = True,
    critic_feedback: str | None = None,
) -> str:
    """
    Draft a cafe manager reply for a negative review (rating 1 or 2).
    When strict_constraints=True, enforces <= 40 words, no refund promises,
    and directly addressing the specific complaint.
    """
    if strict_constraints:
        feedback_block = f"\nCritic rejection feedback to fix: {critic_feedback}\n" if critic_feedback else ""
        prompt = f"""You are the manager of {CAFE_NAME} in Ahmedabad replying to a dissatisfied guest.
Write a polite, empathetic reply addressing the SPECIFIC issue mentioned in the review.

STRICT RULES:
1. Maximum 40 words (aim for 22 to 34 words).
2. NEVER promise or mention a refund, reimbursement, or money back.
3. Explicitly reference the specific complaint from the review (do not write a generic template).
{feedback_block}
Customer rating: {review['rating']}/5
Review: "{review['text']}"

Return ONLY the reply text.
"""
    else:
        # Unconstrained baseline prompt (used for 'without critic' comparison)
        prompt = f"""You are a customer support representative for {CAFE_NAME}.
Write a warm, thorough, apologetic customer service response to this negative review and offer full support to make it right.

Customer rating: {review['rating']}/5
Review: "{review['text']}"

Return ONLY the reply text.
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0),
    )
    time.sleep(1.5)
    return (response.text or "").strip().strip('"')


def _extract_complaint_keywords(review_text: str) -> set[str]:
    stopwords = {
        "the", "and", "for", "was", "were", "with", "that", "this", "from", "have",
        "had", "not", "but", "our", "out", "into", "very", "too", "when", "asked",
        "ordered", "received", "instead", "during", "every", "been", "since",
    }
    words = re.findall(r"[a-z]{4,}", review_text.lower())
    return {w for w in words if w not in stopwords}


def critic_agent(client, review: dict, reply: str) -> dict:
    """
    Evaluate a drafted reply against three rules:
      1. Word count <= 40 words
      2. Does NOT promise a refund
      3. Directly addresses the specific complaint (does not ignore it)
    Returns {'approved': bool, 'word_count': int, 'within_40_words': bool,
             'no_refund_promise': bool, 'addresses_complaint': bool, 'feedback': str}.
    """
    words = reply.split()
    word_count = len(words)
    within_40 = word_count <= 40
    no_refund = not bool(REFUND_PATTERN.search(reply))

    # Deterministic keyword overlap check + LLM verification for complaint specificity
    comp_kws = _extract_complaint_keywords(review["text"])
    reply_words = set(re.findall(r"[a-z]{4,}", reply.lower()))
    has_keyword_overlap = len(comp_kws & reply_words) >= 1

    llm_prompt = f"""You are a strict quality critic reviewing a cafe manager's reply to a customer complaint.
Check ONLY whether the reply specifically acknowledges or addresses the customer's concrete complaint
(rather than ignoring it with a generic 'sorry for the inconvenience').

Customer review: "{review['text']}"
Manager reply: "{reply}"

Return ONLY valid JSON: {{"addresses_complaint": true or false, "reason": "<short explanation>"}}
"""
    resp = client.models.generate_content(
        model=MODEL_NAME,
        contents=llm_prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
        ),
    )
    time.sleep(1.5)
    try:
        parsed = json.loads((resp.text or "{}").strip())
        llm_addresses = bool(parsed.get("addresses_complaint", False))
        llm_reason = str(parsed.get("reason", ""))
    except json.JSONDecodeError:
        llm_addresses = has_keyword_overlap
        llm_reason = "Checked keyword overlap."

    addresses_complaint = llm_addresses or has_keyword_overlap

    reasons = []
    if not within_40:
        reasons.append(f"Reply has {word_count} words (exceeds 40-word limit).")
    if not no_refund:
        reasons.append("Reply promises or mentions a refund.")
    if not addresses_complaint:
        reasons.append(f"Reply ignores the specific complaint ({llm_reason}).")

    approved = within_40 and no_refund and addresses_complaint
    return {
        "approved": approved,
        "word_count": word_count,
        "within_40_words": within_40,
        "no_refund_promise": no_refund,
        "addresses_complaint": addresses_complaint,
        "feedback": "Approved." if approved else " ".join(reasons),
    }


def run_tagger_on_all_30() -> float:
    """Part 1: Tag all 30 reviews and save tagged_reviews.csv with rating-sentiment match percentage."""
    reviews = load_reviews(REVIEWS_CSV)
    client = get_client()

    tagged_rows = []
    matches = 0

    for idx, rev in enumerate(reviews, start=1):
        expected_sent = rating_to_sentiment(rev["rating"])
        tag = tagger_agent(client, rev["text"])
        pred_sent = tag["sentiment"]
        theme = tag["theme"]
        is_match = (pred_sent == expected_sent)
        if is_match:
            matches += 1

        tagged_rows.append({
            "review_id": rev["review_id"],
            "rating": rev["rating"],
            "text": rev["text"],
            "rating_sentiment": expected_sent,
            "predicted_sentiment": pred_sent,
            "theme": theme,
            "sentiment_match": is_match,
        })
        print(
            f"[{idx:02d}/30] {rev['review_id']} (rating={rev['rating']}) | "
            f"expected={expected_sent:8s} | pred={pred_sent:8s} | theme={theme:20s} | match={is_match}"
        )

    match_pct = round((matches / len(reviews)) * 100.0, 2) if reviews else 0.0

    with open(TAGGED_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "review_id",
                "rating",
                "text",
                "rating_sentiment",
                "predicted_sentiment",
                "theme",
                "sentiment_match",
                "match_percentage",
            ],
        )
        writer.writeheader()
        for r in tagged_rows:
            writer.writerow({**r, "match_percentage": match_pct})

    print(f"\nRating-based sentiment match: {match_pct}% ({matches}/{len(reviews)})")
    print(f"Saved tagged reviews to {TAGGED_CSV}")
    return match_pct


if __name__ == "__main__":
    run_tagger_on_all_30()
