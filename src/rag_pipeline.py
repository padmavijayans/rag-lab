from langsmith import traceable
from llama_index.core.schema import MetadataMode, TextNode
from src.gateway import check_compliance_guardrail, generate_text
from src.redis_layer import (
    append_buffer_turn,
    get_buffer_turns,
    get_cached_answer,
    get_session_memory,
    set_cached_answer,
)
from src.retrieve import retrieve_relevant_chunks


def build_grounded_nodes(chunks: list[dict]) -> list[TextNode]:
    nodes: list[TextNode] = []
    for c in chunks:
        node = TextNode(
            text=c["text"],
            id_=c["point_id"],
            metadata={
                "doc_id": c["doc_id"],
                "source_file": c["source_file"],
                "section": c["section"],
                "chunk_type": c["chunk_type"],
                "chunk_index": c["chunk_index"],
                "rerank_score": round(c.get("rerank_score", 0.0), 4),
            },
        )
        nodes.append(node)
    return nodes


def assemble_context(nodes: list[TextNode], session_id: str) -> str:
    memory = get_session_memory(session_id)
    recent_turns = get_buffer_turns(session_id)[-4:]

    mem_block = "\n".join(f"- {k}: {v}" for k, v in memory.items()) or "None"
    history_block = "\n".join(f"{t['role'].upper()}: {t['content']}" for t in recent_turns) or "None"

    evidence_blocks = []
    for idx, node in enumerate(nodes, start=1):
        m = node.metadata
        citation_tag = f"[DOC:{m['doc_id']}]"
        header = (
            f"Source #{idx} | Citation Tag: {citation_tag} | "
            f"File: {m['source_file']} | Section: {m['section']} | Type: {m['chunk_type']}"
        )
        content = node.get_content(metadata_mode=MetadataMode.NONE)
        evidence_blocks.append(f"{header}\n{content}")

    joined_evidence = "\n\n---\n\n".join(evidence_blocks)
    return (
        f"SESSION MEMORY:\n{mem_block}\n\n"
        f"RECENT CONVERSATION:\n{history_block}\n\n"
        f"RETRIEVED MANUAL EVIDENCE:\n{joined_evidence}"
    )


@traceable(name="rag_answer_query", run_type="chain")
def answer_query(session_id: str, query: str, index_version: str = "v1") -> dict:
    cached = get_cached_answer(query, index_version)
    if cached:
        return {"answer": cached, "from_cache": True, "citations": []}

    nodes = build_grounded_nodes(retrieve_relevant_chunks(query))
    context_str = assemble_context(nodes, session_id)
    allowed_doc_ids = {n.metadata["doc_id"] for n in nodes}

    system_prompt = (
        "Answer ONLY using the RETRIEVED MANUAL EVIDENCE. "
        "Every factual claim, number, or table value MUST include its exact inline tag like [DOC:manual_name]. "
        "If the evidence does not contain the answer, say 'Not found in provided manuals.' Do not guess."
    )
    user_prompt = f"{context_str}\n\nUSER QUERY: {query}"

    draft_answer = generate_text(user_prompt, system_prompt=system_prompt)
    ok, reason = check_compliance_guardrail(draft_answer, allowed_doc_ids)
    if not ok:
        final_answer = f"Response blocked by compliance guardrail ({reason}). Please refine your query."
    else:
        final_answer = draft_answer
        set_cached_answer(query, index_version, final_answer)

    append_buffer_turn(session_id, "user", query)
    append_buffer_turn(session_id, "assistant", final_answer)

    citations = [
        {
            "citation_tag": f"[DOC:{n.metadata['doc_id']}]",
            "source_file": n.metadata["source_file"],
            "section": n.metadata["section"],
            "chunk_index": n.metadata["chunk_index"],
            "score": n.metadata["rerank_score"],
        }
        for n in nodes
    ]
    return {"answer": final_answer, "from_cache": False, "citations": citations}


if __name__ == "__main__":
    out = answer_query(
        session_id="lab-session-1",
        query="what is the annual benefit for silver, gold and platinum?",
    )
    print(out["answer"])
    print("\nStructured Metadata Citations:", out["citations"])