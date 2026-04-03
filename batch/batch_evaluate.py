#!/usr/bin/env python3
"""
Batch RAGAS evaluation for LLM outputs.

Dataset format (JSON list):
[
  {
    "question": "...",
    "answer": "...",                     # optional if --generate-missing is enabled
    "retrieved_contexts": ["...", "..."],# required
    "expected_response": "..."           # optional, used as reference if present
  }
]

Usage:
  export OPENAI_API_KEY="..."
  python batch_evaluate.py --dataset evaluation_dataset.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List

from openai import OpenAI

import ragas_evaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("evals_batch.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)
SCRIPT_DIR = Path(__file__).resolve().parent


def load_evaluation_dataset(dataset_path: str) -> List[Dict]:
    path = Path(dataset_path)
    if not path.exists():
        logger.error("Dataset file not found: %s", dataset_path)
        sys.exit(1)

    with path.open("r", encoding="utf-8") as f:
        dataset = json.load(f)

    if not isinstance(dataset, list):
        logger.error("Dataset must be a JSON array of examples.")
        sys.exit(1)

    logger.info("Loaded %d evaluation items from %s", len(dataset), dataset_path)
    return dataset


def generate_answer_with_openai(
    client: OpenAI, question: str, contexts: List[str], model: str
) -> str:
    context_block = "\n\n".join(contexts)
    prompt = (
        "Answer the question using only the provided context.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )
    completion = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return completion.choices[0].message.content or ""


def run_batch_evaluation(
    dataset: List[Dict],
    evaluator_model: str,
    embedding_model: str,
    generate_missing: bool,
    generation_model: str,
) -> List[Dict]:
    client = OpenAI() if generate_missing else None
    results: List[Dict] = []

    for i, item in enumerate(dataset, 1):
        question = str(item.get("question", "")).strip()
        answer = str(item.get("answer", "")).strip()
        contexts = item.get("retrieved_contexts") or item.get("contexts") or []
        expected = str(item.get("expected_response", "")).strip()
        category = str(item.get("category", "unknown")).strip()

        if not question:
            logger.warning("[%d/%d] Skipping item: missing question", i, len(dataset))
            continue
        if not isinstance(contexts, list) or not contexts:
            logger.warning("[%d/%d] Skipping item: missing retrieved_contexts", i, len(dataset))
            continue

        if not answer and generate_missing:
            try:
                answer = generate_answer_with_openai(client, question, contexts, generation_model)  # type: ignore[arg-type]
            except Exception as exc:  # noqa: BLE001
                logger.warning("[%d/%d] Generation failed: %s", i, len(dataset), exc)
                answer = ""

        logger.info("[%d/%d] Evaluating: %s", i, len(dataset), question[:80])
        scores = ragas_evaluator.evaluate_response_quality(
            question=question,
            answer=answer,
            contexts=contexts,
            reference_answer=expected or None,
            evaluator_model=evaluator_model,
            embedding_model=embedding_model,
        )

        result = {
            "question": question,
            "category": category,
            "answer": answer,
            "expected_response": expected,
            "retrieved_contexts": contexts,
            "scores": scores,
        }
        results.append(result)

        if "error" in scores:
            logger.warning("  Evaluation error: %s", scores["error"])
        else:
            formatted = ", ".join(
                f"{k}: {v:.3f}" if isinstance(v, (int, float)) else f"{k}: {v}"
                for k, v in scores.items()
            )
            logger.info("  Scores: %s", formatted)

    return results


def compute_aggregate_metrics(results: List[Dict]) -> Dict[str, Dict]:
    metric_values: Dict[str, List[float]] = {}
    for result in results:
        scores = result.get("scores", {})
        if not isinstance(scores, dict) or "error" in scores:
            continue
        for metric_name, value in scores.items():
            if isinstance(value, (int, float)) and value == value:  # filter NaN
                metric_values.setdefault(metric_name, []).append(float(value))

    aggregates: Dict[str, Dict] = {}
    for metric_name, values in metric_values.items():
        aggregates[metric_name] = {
            "mean": sum(values) / len(values),
            "min": min(values),
            "max": max(values),
            "count": len(values),
        }
    return aggregates


def print_summary(results: List[Dict], aggregates: Dict[str, Dict]) -> None:
    print("\n" + "=" * 80)
    print("BATCH EVALUATION RESULTS")
    print("=" * 80)

    for i, result in enumerate(results, 1):
        print(f"\n--- Item {i} [{result['category']}] ---")
        print(f"Q: {result['question']}")
        answer = result.get("answer", "")
        print(f"A: {answer[:220]}{'...' if len(answer) > 220 else ''}")
        scores = result.get("scores", {})
        if "error" in scores:
            print(f"  EVALUATION ERROR: {scores['error']}")
        else:
            for metric, value in scores.items():
                if isinstance(value, (int, float)):
                    print(f"  {metric}: {value:.4f}")
                else:
                    print(f"  {metric}: {value}")

    print("\n" + "=" * 80)
    print("AGGREGATE METRICS")
    print("=" * 80)

    if not aggregates:
        print("No valid metric scores to aggregate.")
        return

    print(f"\n{'Metric':<45} {'Mean':>8} {'Min':>8} {'Max':>8} {'Count':>6}")
    print("-" * 80)
    for metric_name, stats in aggregates.items():
        print(
            f"{metric_name:<45} {stats['mean']:>8.4f} "
            f"{stats['min']:>8.4f} {stats['max']:>8.4f} {stats['count']:>6}"
        )
    print("\n" + "=" * 80)


def save_results(results: List[Dict], aggregates: Dict[str, Dict], output_path: str) -> None:
    payload = {"per_question_results": results, "aggregate_metrics": aggregates}
    out_path = Path(output_path)
    if not out_path.is_absolute():
        out_path = SCRIPT_DIR / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    logger.info("Saved results to %s", out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch RAGAS evaluation for LLM outputs")
    parser.add_argument(
        "--dataset",
        default=str(SCRIPT_DIR / "evaluation_dataset.json"),
        help="Path to evaluation dataset JSON",
    )
    parser.add_argument(
        "--output",
        default=str(SCRIPT_DIR / "batch_evaluation_results.json"),
        help="Output JSON path",
    )
    parser.add_argument(
        "--evaluator-model",
        default="gpt-4o-mini",
        help="Model used by RAGAS judge",
    )
    parser.add_argument(
        "--embedding-model",
        default="text-embedding-3-small",
        help="Embedding model used by RAGAS metrics",
    )
    parser.add_argument(
        "--generate-missing",
        action="store_true",
        help="Generate missing answers with OpenAI using retrieved contexts",
    )
    parser.add_argument(
        "--generation-model",
        default="gpt-4o-mini",
        help="Model used when --generate-missing is enabled",
    )

    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        logger.error("OPENAI_API_KEY environment variable is not set.")
        sys.exit(1)

    dataset = load_evaluation_dataset(args.dataset)
    results = run_batch_evaluation(
        dataset=dataset,
        evaluator_model=args.evaluator_model,
        embedding_model=args.embedding_model,
        generate_missing=args.generate_missing,
        generation_model=args.generation_model,
    )
    aggregates = compute_aggregate_metrics(results)
    print_summary(results, aggregates)
    save_results(results, aggregates, args.output)


if __name__ == "__main__":
    main()
