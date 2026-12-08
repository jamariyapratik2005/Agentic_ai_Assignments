import csv
import os
import pickle
import numpy as np
import faiss
from sklearn.datasets import fetch_20newsgroups
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_PATH = os.path.join(BASE_DIR, "helpdesk_faiss.index")
DOCS_PATH = os.path.join(BASE_DIR, "helpdesk_docs.pkl")
EVAL_CSV = os.path.join(BASE_DIR, "retrieval_eval.csv")

CATEGORIES = ["comp.graphics", "rec.autos", "sci.med", "misc.forsale"]
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
INDEX_PER_CAT = 100
HOLDOUT_PER_CAT = 10


def build_or_load_index(force_rebuild: bool = False):
    """
    Load 4 categories from 20 Newsgroups with remove=('headers', 'footers', 'quotes'),
    index 100 non-empty posts per category in FAISS, and hold out 10 posts per category.
    Returns (index, indexed_docs, heldout_docs, embedder).
    """
    embedder = SentenceTransformer(EMBED_MODEL_NAME)

    if not force_rebuild and os.path.exists(INDEX_PATH) and os.path.exists(DOCS_PATH):
        index = faiss.read_index(INDEX_PATH)
        with open(DOCS_PATH, "rb") as f:
            payload = pickle.load(f)
        return index, payload["indexed_docs"], payload["heldout_docs"], embedder

    indexed_docs = []
    heldout_docs = []

    for cat in CATEGORIES:
        ds = fetch_20newsgroups(
            subset="all",
            categories=[cat],
            remove=("headers", "footers", "quotes"),
            shuffle=True,
            random_state=42,
        )
        # Keep non-trivial posts so first 200 chars carry meaningful signal
        clean_posts = [p.strip() for p in ds.data if len(p.strip()) >= 80]
        needed = INDEX_PER_CAT + HOLDOUT_PER_CAT
        if len(clean_posts) < needed:
            raise RuntimeError(f"Not enough posts for {cat}: got {len(clean_posts)}, need {needed}")

        for idx, text in enumerate(clean_posts[:INDEX_PER_CAT]):
            indexed_docs.append({
                "doc_id": f"{cat}_{idx:03d}",
                "category": cat,
                "text": text,
            })

        for idx, text in enumerate(clean_posts[INDEX_PER_CAT:needed]):
            heldout_docs.append({
                "query_id": f"{cat}_holdout_{idx:02d}",
                "category": cat,
                "text": text,
                "query_200": text[:200].replace("\n", " ").strip(),
            })

    texts_to_embed = [d["text"] for d in indexed_docs]
    embeddings = embedder.encode(
        texts_to_embed,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # Cosine similarity on L2-normalized vectors
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)
    with open(DOCS_PATH, "wb") as f:
        pickle.dump({"indexed_docs": indexed_docs, "heldout_docs": heldout_docs}, f)

    return index, indexed_docs, heldout_docs, embedder


def evaluate_retrieval() -> float:
    """Evaluate Precision@3 on the 40 held-out posts (first 200 chars as query) -> retrieval_eval.csv."""
    index, indexed_docs, heldout_docs, embedder = build_or_load_index(force_rebuild=True)

    queries = [h["query_200"] for h in heldout_docs]
    q_embs = embedder.encode(
        queries,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    scores, indices = index.search(q_embs, 3)

    rows = []
    precisions = []

    for i, item in enumerate(heldout_docs):
        true_cat = item["category"]
        top3_cats = [indexed_docs[int(idx)]["category"] for idx in indices[i]]
        top3_scores = [round(float(sc), 4) for sc in scores[i]]

        hits = sum(1 for c in top3_cats if c == true_cat)
        p_at_3 = round(hits / 3.0, 4)
        precisions.append(p_at_3)

        rows.append({
            "query_id": item["query_id"],
            "true_category": true_cat,
            "query_preview": item["query_200"][:80],
            "top3_categories": " | ".join(top3_cats),
            "top3_scores": " | ".join(str(s) for s in top3_scores),
            "precision_at_3": p_at_3,
        })

    with open(EVAL_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "query_id",
                "true_category",
                "query_preview",
                "top3_categories",
                "top3_scores",
                "precision_at_3",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    mean_p3 = round(float(np.mean(precisions)), 4)
    print(f"Indexed {len(indexed_docs)} posts ({INDEX_PER_CAT}/category), evaluated {len(heldout_docs)} held-out queries.")
    print(f"Mean Precision@3: {mean_p3:.4f}")
    print(f"Saved retrieval evaluation to {EVAL_CSV}")
    return mean_p3


if __name__ == "__main__":
    evaluate_retrieval()
