import hashlib
import os
import re
import uuid
from pathlib import Path
import redis
from docling.document_converter import DocumentConverter
from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Document,
    Modifier,
    PointStruct,
    SparseVectorParams,
    VectorParams,
)

COLLECTION_NAME = "tech_manuals_hybrid"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"       # 384 dims, runs on CPU
SPARSE_MODEL = "Qdrant/bm25"                  # Sparse lexical weights for BM25-style matching

qdrant = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
rdb = redis.Redis(
    host=os.getenv("REDIS_HOST", "localhost"),
    port=int(os.getenv("REDIS_PORT", "6379")),
    decode_responses=True,
)
converter = DocumentConverter()
dense_embedder = TextEmbedding(model_name=DENSE_MODEL)
sparse_embedder = SparseTextEmbedding(model_name=SPARSE_MODEL)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_collection() -> None:
    if not qdrant.collection_exists(COLLECTION_NAME):
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "dense": VectorParams(size=384, distance=Distance.COSINE),
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(modifier=Modifier.IDF),
            },
        )


def chunk_markdown_with_tables(md_text: str, doc_id: str, source_file: str) -> list[dict]:
    """Keeps table blocks intact so nested rows/headers stay together, and splits
    narrative sections by headings with section metadata."""
    chunks = []
    current_heading = "General"

    # Split into table blocks vs non-table blocks while preserving structure
    table_pattern = re.compile(r"((?:^\|.*\|\s*$\n?)+)", re.MULTILINE)
    parts = table_pattern.split(md_text)

    for part in parts:
        text = part.strip()
        if not text:
            continue

        # Update heading if present
        headings = re.findall(r"^#{1,4}\s+(.+)$", text, flags=re.MULTILINE)
        if headings:
            current_heading = headings[-1].strip()

        is_table = text.startswith("|")
        if is_table:
            chunks.append({
                "text": f"Section: {current_heading}\nTable Data:\n{text}",
                "metadata": {
                    "doc_id": doc_id,
                    "source_file": source_file,
                    "section": current_heading,
                    "chunk_type": "nested_or_structured_table",
                },
            })
        else:
            # Window narrative paragraphs around ~700 chars with 100-char overlap
            step = 600
            for i in range(0, len(text), step):
                window = text[i : i + 700].strip()
                if len(window) < 40:
                    continue
                chunks.append({
                    "text": f"Section: {current_heading}\n{window}",
                    "metadata": {
                        "doc_id": doc_id,
                        "source_file": source_file,
                        "section": current_heading,
                        "chunk_type": "narrative_or_diagram_caption",
                    },
                })
    return chunks


def cdc_ingest_manuals(manuals_dir: str = "manuals") -> dict[str, int]:
    ensure_collection()
    stats = {"processed": 0, "skipped_unchanged": 0, "upserted_chunks": 0}

    for pdf_path in sorted(Path(manuals_dir).glob("*.pdf")):
        doc_id = pdf_path.stem
        digest = file_sha256(pdf_path)
        cdc_key = f"cdc:manual_hash:{doc_id}"

        if rdb.get(cdc_key) == digest:
            stats["skipped_unchanged"] += 1
            continue

        result = converter.convert(str(pdf_path))
        md_output = result.document.export_to_markdown()
        chunks = chunk_markdown_with_tables(md_output, doc_id=doc_id, source_file=pdf_path.name)

        texts = [c["text"] for c in chunks]
        if not texts:
            rdb.set(cdc_key, digest)
            stats["processed"] += 1
            continue

        dense_vecs = list(dense_embedder.embed(texts))
        sparse_vecs = list(sparse_embedder.embed(texts))

        points = []
        for idx, (chunk, d_vec, s_vec) in enumerate(zip(chunks, dense_vecs, sparse_vecs)):
            point_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc_id}:{idx}"))
            payload = {**chunk["metadata"], "chunk_index": idx, "text": chunk["text"]}
            points.append(
                PointStruct(
                    id=point_uuid,
                    vector={
                        "dense": d_vec.tolist(),
                        "sparse": {
                            "indices": s_vec.indices.tolist(),
                            "values": s_vec.values.tolist(),
                        },
                    },
                    payload=payload,
                )
            )

        qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
        rdb.set(cdc_key, digest)
        stats["processed"] += 1
        stats["upserted_chunks"] += len(points)

    return stats

if __name__ == "__main__":
    print("Starting document ingestion...")

    stats = cdc_ingest_manuals("manuals")

    print("Document ingestion completed.")
    print(f"Processed documents: {stats['processed']}")
    print(f"Skipped unchanged: {stats['skipped_unchanged']}")
    print(f"Upserted chunks: {stats['upserted_chunks']}")