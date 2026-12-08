import os
import re
import numpy as np
from pypdf import PdfReader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
POLICY_PDF = os.path.join(BASE_DIR, "gym_policy.pdf")

# Base fees (INR) matching gym_policy.pdf
BASE_FEES = {
    1: 2000,
    3: 5400,
    6: 9600,
    12: 16800,
}

_INDEX = None
_CHUNKS = None
_EMBEDDER = None


def _load_and_chunk_pdf(pdf_path: str = POLICY_PDF, chunk_size: int = 380, overlap: int = 60) -> list[str]:
    """Extract text from gym_policy.pdf and split into overlapping chunks."""
    reader = PdfReader(pdf_path)
    full_text = "\n".join((page.extract_text() or "") for page in reader.pages)
    cleaned = re.sub(r"\s+", " ", full_text).strip()

    chunks = []
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start = end - overlap
    return chunks


def _build_faiss_index():
    """Build a local FAISS index using sentence-transformers all-MiniLM-L6-v2."""
    global _INDEX, _CHUNKS, _EMBEDDER
    if _INDEX is not None:
        return _INDEX, _CHUNKS, _EMBEDDER

    import faiss
    from sentence_transformers import SentenceTransformer

    _CHUNKS = _load_and_chunk_pdf(POLICY_PDF)
    _EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = _EMBEDDER.encode(_CHUNKS, convert_to_numpy=True, normalize_embeddings=True).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # Inner product on normalized vectors = cosine similarity
    index.add(embeddings)
    _INDEX = index
    return _INDEX, _CHUNKS, _EMBEDDER


def search_policy(question: str) -> list[dict]:
    """
    Search IronPulse Fitness Club's gym_policy.pdf using local embeddings + FAISS
    and return the top 3 most relevant text chunks.
    """
    index, chunks, embedder = _build_faiss_index()
    q_vec = embedder.encode([question], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    k = min(3, len(chunks))
    scores, indices = index.search(q_vec, k)

    results = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
        results.append({
            "rank": rank,
            "score": round(float(score), 4),
            "chunk": chunks[int(idx)],
        })
    return results


def fee_calculator(plan_months: int, discount_pct: float = 0.0, gst_pct: float = 18.0) -> dict:
    """
    Calculate the total membership fee in Indian Rupees (INR) for 1, 3, 6, or 12 months
    after applying discount_pct and then gst_pct.
    """
    months = int(plan_months)
    if months not in BASE_FEES:
        return {
            "error": f"Invalid plan_months={months}. Allowed values are 1, 3, 6, or 12.",
        }

    base_fee = float(BASE_FEES[months])
    discount_amount = round(base_fee * (float(discount_pct) / 100.0), 2)
    discounted_fee = round(base_fee - discount_amount, 2)
    gst_amount = round(discounted_fee * (float(gst_pct) / 100.0), 2)
    total_fee_inr = round(discounted_fee + gst_amount, 2)

    return {
        "plan_months": months,
        "base_fee_inr": base_fee,
        "discount_pct": float(discount_pct),
        "discount_amount_inr": discount_amount,
        "subtotal_after_discount_inr": discounted_fee,
        "gst_pct": float(gst_pct),
        "gst_amount_inr": gst_amount,
        "total_fee_inr": total_fee_inr,
    }


if __name__ == "__main__":
    # Verify fee_calculator
    f1 = fee_calculator(1, 0, 18)
    assert f1["total_fee_inr"] == 2360.0
    f6 = fee_calculator(6, 10, 18)
    assert f6["total_fee_inr"] == 10195.2
    f12 = fee_calculator(12, 15, 18)
    assert f12["total_fee_inr"] == 16850.4
    print("fee_calculator asserts passed!")

    # Test search_policy on 5 questions
    test_questions = [
        "What are the membership fees for 1, 3, 6, and 12 months?",
        "How many days can I freeze a 6-month membership?",
        "What is the cancellation and refund rule within 7 days?",
        "How many free guest passes do 12-month members get?",
        "What are the gym opening hours on Sunday?",
    ]

    for i, q in enumerate(test_questions, start=1):
        hits = search_policy(q)
        assert len(hits) == 3, f"Expected 3 chunks, got {len(hits)}"
        print(f"\n[Test {i}/5] Q: {q}")
        for h in hits:
            print(f"  Rank {h['rank']} (score={h['score']}): {h['chunk'][:120]}...")
