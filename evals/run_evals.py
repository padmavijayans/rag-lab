import asyncio
import os
from deepeval.metrics import FaithfulnessMetric
from deepeval.models import OpenAIModel
from deepeval.test_case import LLMTestCase
from openai import AsyncOpenAI
from ragas.embeddings.base import embedding_factory
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithReference,
    Faithfulness,
)
from src.rag_pipeline import answer_query
from src.retrieve import retrieve_relevant_chunks

TEST_CASES = [
    {
        "question": "What are the levels of core International Medical Insurance?",
        "ground_truth": "There are three levels of core International Medical Insurance: Silver, Gold and Platinum. Refer to the Cigna Sales Brochure for further information.",
    },
]

OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
JUDGE_MODEL = "openai/gpt-4o-mini"
EMBEDDING_MODEL = "openai/text-embedding-3-small"


async def run_evaluation() -> None:
    # 1. Configure DeepEval judge via OpenRouter
    deepeval_judge = OpenAIModel(
        model=JUDGE_MODEL,
        api_key=OPENROUTER_API_KEY,
        base_url=OPENROUTER_BASE_URL,
    )

    # 2. Configure Ragas judge & embeddings via OpenRouter
    openrouter_client = AsyncOpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=OPENROUTER_API_KEY,
    )
    ragas_llm = llm_factory(JUDGE_MODEL, client=openrouter_client)
    ragas_embeddings = embedding_factory(
        "openai", model=EMBEDDING_MODEL, client=openrouter_client
    )

    faithfulness_metric = Faithfulness(llm=ragas_llm)
    relevancy_metric = AnswerRelevancy(llm=ragas_llm, embeddings=ragas_embeddings)
    precision_metric = ContextPrecisionWithReference(llm=ragas_llm)

    for item in TEST_CASES:
        q = item["question"]
        chunks = retrieve_relevant_chunks(q, final_top_n=4)
        contexts = [c["text"] for c in chunks]
        res = answer_query(session_id="eval-session", query=q)

        # DeepEval async check (avoids nest_asyncio crash)
        de_metric = FaithfulnessMetric(threshold=0.7, model=deepeval_judge)
        tc = LLMTestCase(
            input=q,
            actual_output=res["answer"],
            retrieval_context=contexts,
        )
        await de_metric.a_measure(tc)
        print(
            f"DeepEval Faithfulness [{q[:40]}...]: "
            f"score={de_metric.score}, passed={de_metric.is_successful()}"
        )

        # Ragas v0.4+ collections scoring
        f_score = await faithfulness_metric.ascore(
            user_input=q, response=res["answer"], retrieved_contexts=contexts
        )
        r_score = await relevancy_metric.ascore(
            user_input=q, response=res["answer"]
        )
        p_score = await precision_metric.ascore(
            user_input=q,
            reference=item["ground_truth"],
            retrieved_contexts=contexts,
        )
        print(
            f"Ragas Scores -> Faithfulness: {f_score.value:.3f}, "
            f"Relevancy: {r_score.value:.3f}, Precision: {p_score.value:.3f}"
        )


if __name__ == "__main__":
    asyncio.run(run_evaluation())
