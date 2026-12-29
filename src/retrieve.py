import os
from collections import defaultdict
from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from langsmith import traceable
from qdrant_client import QdrantClient
from qdrant_client.models import Prefetch, Fusion, FusionQuery
from src.gateway import generate_text

COLLECTION_NAME = "tech_manuals_hybrid"
qdrant = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
dense_embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
sparse_embedder = SparseTextEmbedding(model_name="Qdrant/bm25")
reranker = TextCrossEncoder(model_name="BAAI/bge-reranker-base")


@traceable(name="decompose_query", run_type="chain")
def decompose_query(user_query: str) -> list[str]:
    prompt = (
        "Split the user's technical question into 1 to 3 concise, standalone search sub-queries. "
        "Keep exact part numbers, fault codes, and table terms intact. "
        "Return one sub-query per line with no bullets or numbering.\n\n"
        f"Question: {user_query}"
    )
    raw = generate_text(prompt, system_prompt="You are a query decomposition engine.")
    sub_queries = [line.strip("-* 0123456789.") for line in raw.splitlines() if line.strip()]
    return sub_queries[:3] if sub_queries else [user_query]


def rrf_fuse(ranked_lists: list[list[dict]], k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion: score(d) = sum(1 / (k + rank_i(d)))."""
    scores: dict[str, float] = defaultdict(float)
    docs_by_id: dict[str, dict] = {}

    for results in ranked_lists:
        for rank, item in enumerate(results, start=1):
            pid = item["point_id"]
            scores[pid] += 1.0 / (k + rank)
            docs_by_id[pid] = item

    fused = sorted(docs_by_id.values(), key=lambda x: scores[x["point_id"]], reverse=True)
    for item in fused:
        item["rrf_score"] = scores[item["point_id"]]
    return fused


@traceable(name="hybrid_retrieve_and_rerank", run_type="retriever")
def retrieve_relevant_chunks(
    user_query: str, top_k_per_query: int = 6, final_top_n: int = 5
) -> list[dict]:
    sub_queries = decompose_query(user_query)
    all_ranked_lists: list[list[dict]] = []

    for sq in sub_queries:
        d_vec = next(dense_embedder.embed([sq])).tolist()
        s_vec = next(sparse_embedder.embed([sq]))

        # Qdrant native hybrid prefetch + RRF
        res = qdrant.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                Prefetch(query=d_vec, using="dense", limit=top_k_per_query),
                Prefetch(
                    query={"indices": s_vec.indices.tolist(), "values": s_vec.values.tolist()},
                    using="sparse",
                    limit=top_k_per_query,
                ),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=top_k_per_query,
            with_payload=True,
        )

        formatted = []
        for pt in res.points:
            payload = pt.payload or {}
            formatted.append({
                "point_id": str(pt.id),
                "text": payload.get("text", ""),
                "doc_id": payload.get("doc_id", "unknown"),
                "source_file": payload.get("source_file", "unknown"),
                "section": payload.get("section", "unknown"),
                "chunk_type": payload.get("chunk_type", "text"),
                "chunk_index": payload.get("chunk_index", -1),
            })
        all_ranked_lists.append(formatted)

    fused_candidates = rrf_fuse(all_ranked_lists)[:12]
    if not fused_candidates:
        return []

    # Cross-encoder reranking over candidate passages
    passages = [c["text"] for c in fused_candidates]
    rerank_scores = list(reranker.rerank(user_query, passages))
    for cand, r_score in zip(fused_candidates, rerank_scores):
        cand["rerank_score"] = float(r_score)

    fused_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
    return fused_candidates[:final_top_n]