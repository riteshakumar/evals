from __future__ import annotations

import os
from typing import Dict, List, Optional

from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

try:
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.metrics import (
        BleuScore,
        Faithfulness,
        NonLLMContextPrecisionWithReference,
        ResponseRelevancy,
        RougeScore,
    )

    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False


def _non_empty_text_list(values: List[str]) -> List[str]:
    return [v.strip() for v in values if isinstance(v, str) and v.strip()]


def evaluate_response_quality(
    question: str,
    answer: str,
    contexts: List[str],
    reference_answer: Optional[str] = None,
    evaluator_model: str = "gpt-4o-mini",
    embedding_model: str = "text-embedding-3-small",
) -> Dict[str, float]:
    """
    Evaluate a (question, contexts, answer) sample with RAGAS.
    Returns a metric dictionary or an {"error": "..."} payload.
    """
    if not RAGAS_AVAILABLE:
        return {"error": "RAGAS not available. Install dependencies from evals/batch/requirements.txt"}

    if not isinstance(question, str) or not question.strip():
        return {"error": "Question must be a non-empty string."}
    if not isinstance(answer, str) or not answer.strip():
        return {"error": "Answer must be a non-empty string."}

    clean_contexts = _non_empty_text_list(contexts or [])
    if not clean_contexts:
        return {"error": "Contexts must be a non-empty list of non-empty strings."}

    base_url = os.environ.get("OPENAI_API_BASE")
    evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model=evaluator_model, base_url=base_url))
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model=embedding_model, base_url=base_url)
    )

    metrics = [
        ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
        Faithfulness(llm=evaluator_llm),
        NonLLMContextPrecisionWithReference(),
        BleuScore(),
        RougeScore(),
    ]

    sample = SingleTurnSample(
        user_input=question.strip(),
        response=answer.strip(),
        retrieved_contexts=clean_contexts,
        reference=(reference_answer.strip() if isinstance(reference_answer, str) and reference_answer.strip() else "\n".join(clean_contexts)),
        reference_contexts=clean_contexts,
    )

    result = evaluate(
        dataset=EvaluationDataset(samples=[sample]),
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )
    return result.scores[0]
