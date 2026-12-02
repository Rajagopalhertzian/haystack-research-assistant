#!/usr/bin/env python
"""
Evaluation Runner Script.

Runs comprehensive evaluation using RAGAS and custom metrics.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import aiohttp

from haystack_research.evaluation.metrics import (
    RAGASEvaluator,
    EvaluationConfig,
    create_evaluation_dataset,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EvaluationRunner:
    """Runs evaluation against the API."""

    def __init__(self, api_url: str):
        self.api_url = api_url.rstrip("/")
        self.session: aiohttp.ClientSession = None

    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()

    async def run_research(self, question: str, context: Dict = None) -> Dict[str, Any]:
        """Run research via API."""
        async with self.session.post(
            f"{self.api_url}/api/v1/research",
            json={
                "question": question,
                "context": context or {},
                "depth": "standard",
            },
        ) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Research failed: {await resp.text()}")
            return await resp.json()

    async def get_research_result(self, job_id: str) -> Dict[str, Any]:
        """Get research result."""
        async with self.session.get(
            f"{self.api_url}/api/v1/research/{job_id}"
        ) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Get result failed: {await resp.text()}")
            return await resp.json()

    async def wait_for_completion(self, job_id: str, timeout: int = 300) -> Dict[str, Any]:
        """Wait for research job to complete."""
        import time
        start = time.time()

        while time.time() - start < timeout:
            result = await self.get_research_result(job_id)
            if result["status"] == "completed":
                return result
            elif result["status"] == "failed":
                raise RuntimeError(f"Research failed: {result.get('error')}")
            await asyncio.sleep(5)

        raise TimeoutError(f"Research job {job_id} timed out")


async def run_evaluation(
    dataset_path: str,
    api_url: str,
    output_path: str,
    metrics: List[str],
    config: EvaluationConfig,
) -> Dict[str, Any]:
    """Run evaluation on dataset."""

    # Load dataset
    samples = []
    with open(dataset_path) as f:
        for line in f:
            samples.append(json.loads(line))

    logger.info(f"Loaded {len(samples)} evaluation samples")

    # Initialize evaluator
    evaluator = RAGASEvaluator(config)

    # Run evaluation
    all_results = {}

    async with EvaluationRunner(api_url) as runner:
        for i, sample in enumerate(samples):
            logger.info(f"Evaluating sample {i+1}/{len(samples)}: {sample['question'][:50]}...")

            try:
                # Run research
                job = await runner.run_research(sample["question"], sample.get("context"))
                result = await runner.wait_for_completion(job["job_id"])

                # Extract answer and contexts
                answer = result.get("result", {}).get("report", "")
                contexts = [doc.get("content", "") for doc in result.get("retrieved_docs", [])]

                # Evaluate
                eval_results = evaluator.evaluate_single(
                    question=sample["question"],
                    answer=answer,
                    contexts=contexts,
                    ground_truth=sample.get("ground_truth"),
                    ground_truth_citations=sample.get("ground_truth_citations"),
                    predicted_tables=result.get("tables", []),
                    ground_truth_tables=sample.get("ground_truth_tables", []),
                    reasoning_chain=result.get("reasoning_chain", []),
                    required_hops=sample.get("required_hops", 3),
                )

                # Store results
                for metric, eval_result in eval_results.items():
                    if metric not in all_results:
                        all_results[metric] = []
                    all_results[metric].append(eval_result)

            except Exception as e:
                logger.error(f"Sample {i+1} failed: {e}")
                # Add failed results
                for metric in metrics:
                    if metric not in all_results:
                        all_results[metric] = []
                    from haystack_research.evaluation.metrics import EvaluationResult
                    all_results[metric].append(EvaluationResult(
                        metric_name=metric,
                        score=0.0,
                        details={"error": str(e)},
                        passed=False,
                    ))

    # Aggregate results
    aggregated = evaluator.aggregate_results(all_results)

    # Prepare output
    output = {
        "samples": len(samples),
        "metrics": aggregated,
        "details": {
            metric: [
                {
                    "score": r.score,
                    "passed": r.passed,
                    "details": r.details,
                }
                for r in results
            ]
            for metric, results in all_results.items()
        },
    }

    # Save results
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    logger.info(f"Evaluation complete. Results saved to {output_path}")

    # Print summary
    print("\n=== Evaluation Summary ===")
    for metric, stats in aggregated.items():
        status = "✅" if stats.get("pass_rate", 0) >= 0.8 else "❌"
        print(f"{status} {metric}: mean={stats['mean']:.3f}, pass_rate={stats['pass_rate']:.1%}")

    return output


def main():
    parser = argparse.ArgumentParser(description="Run evaluation")
    parser.add_argument("--dataset", required=True, help="Path to evaluation dataset (JSONL)")
    parser.add_argument("--api-url", required=True, help="API base URL")
    parser.add_argument("--output", required=True, help="Output path for results")
    parser.add_argument("--metrics", nargs="+", default=[
        "faithfulness", "answer_relevancy", "context_precision", "context_recall",
        "citation_accuracy", "table_extraction_f1", "multi_hop_completeness", "hallucination_rate"
    ], help="Metrics to evaluate")

    # Thresholds
    parser.add_argument("--faithfulness", type=float, default=0.85)
    parser.add_argument("--citation-accuracy", type=float, default=0.90)
    parser.add_argument("--answer-relevancy", type=float, default=0.80)
    parser.add_argument("--context-precision", type=float, default=0.75)
    parser.add_argument("--context-recall", type=float, default=0.75)
    parser.add_argument("--table-extraction-f1", type=float, default=0.80)
    parser.add_argument("--multi-hop-completeness", type=float, default=0.70)
    parser.add_argument("--hallucination-rate", type=float, default=0.05)

    args = parser.parse_args()

    config = EvaluationConfig(
        faithfulness_threshold=args.faithfulness,
        citation_accuracy_threshold=args.citation_accuracy,
        answer_relevancy_threshold=args.answer_relevancy,
        context_precision_threshold=args.context_precision,
        context_recall_threshold=args.context_recall,
        table_extraction_f1_threshold=args.table_extraction_f1,
        multi_hop_completeness_threshold=args.multi_hop_completeness,
        hallucination_rate_threshold=args.hallucination_rate,
    )

    asyncio.run(run_evaluation(
        dataset_path=args.dataset,
        api_url=args.api_url,
        output_path=args.output,
        metrics=args.metrics,
        config=config,
    ))


if __name__ == "__main__":
    main()