import os
import re
from typing import Literal
from dotenv import load_dotenv
from google import genai
from langsmith import traceable
from openai import OpenAI

load_dotenv()

_or_client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
)
_gemini_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

# Free-tier model defaults (verify current free slugs in your OpenRouter / AI Studio dashboard)
DEFAULT_CHAT_MODEL = "google/gemini-2.5-flash"
FALLBACK_CHAT_MODEL = "openrouter/free"

PII_PATTERNS = [
    (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "[REDACTED_EMAIL]"),
    (r"\b(?:\+91[\-\s]?)?[6-9]\d{9}\b", "[REDACTED_PHONE]"),
    (r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b", "[REDACTED_ID]"),
]


def redact_sensitive_data(text: str) -> str:
    cleaned = text
    for pattern, token in PII_PATTERNS:
        cleaned = re.sub(pattern, token, cleaned)
    return cleaned


@traceable(name="llm_gateway_generate", run_type="llm")
def generate_text(
    prompt: str,
    system_prompt: str = "You are a precise technical manual assistant.",
    provider: Literal["openrouter", "gemini"] = "openrouter",
    model: str = DEFAULT_CHAT_MODEL,
) -> str:
    safe_system = redact_sensitive_data(system_prompt)
    safe_prompt = redact_sensitive_data(prompt)

    if provider == "gemini":
        resp = _gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=f"{safe_system}\n\n{safe_prompt}",
        )
        return resp.text or ""

    try:
        resp = _or_client.chat.completions.create(
            model=model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": safe_system},
                {"role": "user", "content": safe_prompt},
            ],
        )
        return resp.choices[0].message.content or ""
    except Exception:
        resp = _or_client.chat.completions.create(
            model=FALLBACK_CHAT_MODEL,
            temperature=0.0,
            messages=[
                {"role": "system", "content": safe_system},
                {"role": "user", "content": safe_prompt},
            ],
        )
        return resp.choices[0].message.content or ""


def check_compliance_guardrail(answer: str, allowed_doc_ids: set[str]) -> tuple[bool, str]:
    """Prevents compliance drift: checks that citations reference only retrieved manuals
    and flags unverified absolute safety/compliance guarantees."""
    cited_ids = set(re.findall(r"\[DOC:([^\]]+)\]", answer))
    unknown_citations = cited_ids - allowed_doc_ids
    if unknown_citations:
        return False, f"Compliance drift: cited unretrieved sources {sorted(unknown_citations)}"

    forbidden_claims = ["100% safe", "guaranteed compliant", "no inspection required"]
    lower_ans = answer.lower()
    for phrase in forbidden_claims:
        if phrase in lower_ans:
            return False, f"Compliance drift: disallowed blanket claim '{phrase}'"

    return True, "OK"