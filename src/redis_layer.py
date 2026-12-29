import hashlib
import json
import os
import redis

rdb = redis.Redis(
    host=os.getenv("REDIS_HOST", "localhost"),
    port=int(os.getenv("REDIS_PORT", "6379")),
    decode_responses=True,
)


def append_buffer_turn(session_id: str, role: str, content: str, max_turns: int = 8) -> None:
    key = f"rag:buffer:{session_id}"
    rdb.rpush(key, json.dumps({"role": role, "content": content}))
    rdb.ltrim(key, -max_turns, -1)
    rdb.expire(key, 86400)


def get_buffer_turns(session_id: str) -> list[dict]:
    key = f"rag:buffer:{session_id}"
    return [json.loads(item) for item in rdb.lrange(key, 0, -1)]


def set_session_memory(session_id: str, fact_key: str, fact_value: str) -> None:
    mem_key = f"rag:memory:{session_id}"
    rdb.hset(mem_key, fact_key, fact_value)
    rdb.expire(mem_key, 86400)


def get_session_memory(session_id: str) -> dict[str, str]:
    return rdb.hgetall(f"rag:memory:{session_id}")


def get_cached_answer(query: str, index_version_tag: str) -> str | None:
    digest = hashlib.sha256(f"{index_version_tag}::{query.strip().lower()}".encode()).hexdigest()
    return rdb.get(f"rag:cache:{digest}")


def set_cached_answer(query: str, index_version_tag: str, answer: str, ttl_seconds: int = 3600) -> None:
    digest = hashlib.sha256(f"{index_version_tag}::{query.strip().lower()}".encode()).hexdigest()
    rdb.setex(f"rag:cache:{digest}", ttl_seconds, answer)