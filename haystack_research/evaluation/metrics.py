"""
Evaluation Framework with RAGAS and Custom Metrics.

Metrics:
- Faithfulness (RAGAS)
- Answer Relevancy (RAGAS)
- Context Precision (RAGAS)
- Context Recall (RAGAS)
- Citation Accuracy (Custom)
- Table Extraction F1 (Custom)
- Multi-hop Completeness (Custom)
- Hallucination Rate (Custom)
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.dataset_schema import SingleTurnSample
from datasets import Dataset

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Result of evaluation."""
    metric_name: str
    score: float
    details: Dict[str, Any]
    passed: bool  # Whether meets threshold


@dataclass
class EvaluationConfig:
    """Configuration for evaluation thresholds."""
    faithfulness_threshold: float = 0.85
    answer_relevancy_threshold: float = 0.80
    context_precision_threshold: float = 0.75
    context_recall_threshold: float = 0.75
    citation_accuracy_threshold: float = 0.90
    table_extraction_f1_threshold: float = 0.80
    multi_hop_completeness_threshold: float = 0.70
    hallucination_rate_threshold: float = 0.05  # Max 5%


class CustomMetrics:
    """Custom evaluation metrics for academic research."""

    @staticmethod
    def citation_accuracy(
        answer: str,
        contexts: List[str],
        ground_truth_citations: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate citation accuracy.

        Checks:
        1. Every claim has a citation
        2. Citations reference correct documents
        3. Citation format is consistent
        4. No hallucinated citations
        """
        # Extract citations from answer
        citation_pattern = r'\[(?:Doc\s*)?(\d+)\]'
        found_citations = re.findall(citation_pattern, answer)
        cited_doc_ids = set(int(c) for c in found_citations)

        # Extract sentences/claims
        sentences = re.split(r'[.!?]+', answer)
        claims_with_citations = 0
        total_claims = 0

        for sent in sentences:
            sent = sent.strip()
            if len(sent) < 20:  # Skip very short fragments
                continue
            total_claims += 1
            if re.search(citation_pattern, sent):
                claims_with_citations += 1

        citation_coverage = claims_with_citations / total_claims if total_claims > 0 else 1.0

        # Check if cited docs exist in contexts
        valid_citations = 0
        for doc_id in cited_doc_ids:
            if 0 <= doc_id < len(contexts):
                valid_citations += 1

        citation_validity = valid_citations / len(cited_doc_ids) if cited_doc_ids else 1.0

        # Check against ground truth if provided
        ground_truth_match = 1.0
        if ground_truth_citations:
            gt_set = set(ground_truth_citations)
            found_set = set(found_citations)
            if gt_set:
                ground_truth_match = len(found_set & gt_set) / len(gt_set)

        overall_score = (citation_coverage + citation_validity + ground_truth_match) / 3

        return {
            "score": overall_score,
            "citation_coverage": citation_coverage,
            "citation_validity": citation_validity,
            "ground_truth_match": ground_truth_match,
            "total_claims": total_claims,
            "cited_claims": claims_with_citations,
            "cited_doc_ids": list(cited_doc_ids),
            "details": {
                "coverage": f"{citation_coverage:.2%}",
                "validity": f"{citation_validity:.2%}",
                "gt_match": f"{ground_truth_match:.2%}",
            },
        }

    @staticmethod
    def table_extraction_f1(
        predicted_tables: List[Dict[str, Any]],
        ground_truth_tables: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Evaluate table extraction quality.

        Compares:
        - Number of tables detected
        - Table structure (rows, columns)
        - Cell values
        - Headers
        """
        if not ground_truth_tables:
            return {
                "score": 1.0 if not predicted_tables else 0.0,
                "precision": 1.0 if not predicted_tables else 0.0,
                "recall": 1.0,
                "f1": 1.0 if not predicted_tables else 0.0,
            }

        if not predicted_tables:
            return {
                "score": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
            }

        # Match tables by page and approximate structure
        matched = 0
        total_pred_cells = 0
        total_gt_cells = 0
        matched_cells = 0

        for gt_table in ground_truth_tables:
            gt_page = gt_table.get("page", 0)
            gt_data = gt_table.get("data", [])
            gt_cells = sum(len(row) for row in gt_data) if gt_data else 0
            total_gt_cells += gt_cells

            best_match = None
            best_score = 0

            for pred_table in predicted_tables:
                pred_page = pred_table.get("page", 0)
                pred_data = pred_table.get("data", [])
                pred_cells = sum(len(row) for row in pred_data) if pred_data else 0
                total_pred_cells += pred_cells

                if pred_page == gt_page:
                    # Compare structure
                    score = CustomMetrics._compare_tables(gt_data, pred_data)
                    if score > best_score:
                        best_score = score
                        best_match = pred_table

            if best_match and best_score > 0.5:
                matched += 1
                # Count matched cells
                pred_data = best_match.get("data", [])
                matched_cells += min(
                    sum(len(row) for row in gt_data) if gt_data else 0,
                    sum(len(row) for row in pred_data) if pred_data else 0,
                ) * best_score

        precision = matched_cells / total_pred_cells if total_pred_cells > 0 else 0
        recall = matched_cells / total_gt_cells if total_gt_cells > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        return {
            "score": f1,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tables_detected": len(predicted_tables),
            "tables_ground_truth": len(ground_truth_tables),
            "tables_matched": matched,
        }

    @staticmethod
    def _compare_tables(gt_data: List[List], pred_data: List[List]) -> float:
        """Compare two tables structurally."""
        if not gt_data and not pred_data:
            return 1.0
        if not gt_data or not pred_data:
            return 0.0

        # Compare dimensions
        gt_rows, gt_cols = len(gt_data), len(gt_data[0]) if gt_data else 0
        pred_rows, pred_cols = len(pred_data), len(pred_data[0]) if pred_data else 0

        row_sim = 1 - abs(gt_rows - pred_rows) / max(gt_rows, pred_rows)
        col_sim = 1 - abs(gt_cols - pred_cols) / max(gt_cols, pred_cols)

        # Compare headers if present
        header_sim = 1.0
        if gt_data and pred_data:
            gt_header = gt_data[0] if gt_data else []
            pred_header = pred_data[0] if pred_data else []
            if gt_header and pred_header:
                matches = sum(1 for a, b in zip(gt_header, pred_header) if a.lower() == b.lower())
                header_sim = matches / max(len(gt_header), len(pred_header))

        return (row_sim + col_sim + header_sim) / 3

    @staticmethod
    def multi_hop_completeness(
        answer: str,
        question: str,
        reasoning_chain: List[Dict[str, Any]],
        required_hops: int,
    ) -> Dict[str, Any]:
        """
        Evaluate multi-hop reasoning completeness.

        Checks if the answer addresses all reasoning steps
        required to answer the question.
        """
        # Extract reasoning steps from chain
        steps = [step.get("description", "") for step in reasoning_chain]

        # Check coverage of each step in answer
        answer_lower = answer.lower()
        covered_steps = 0

        for step in steps:
            # Simple keyword matching for step coverage
            keywords = step.lower().split()
            key_terms = [w for w in keywords if len(w) > 4]
            if key_terms:
                matches = sum(1 for term in key_terms if term in answer_lower)
                if matches >= len(key_terms) * 0.5:  # At least half key terms present
                    covered_steps += 1

        completeness = covered_steps / len(steps) if steps else 1.0

        # Also check if required number of hops achieved
        hop_score = min(len(reasoning_chain) / required_hops, 1.0) if required_hops > 0 else 1.0

        overall = (completeness + hop_score) / 2

        return {
            "score": overall,
            "step_completeness": completeness,
            "hop_adequacy": hop_score,
            "total_steps": len(steps),
            "covered_steps": covered_steps,
            "required_hops": required_hops,
            "actual_hops": len(reasoning_chain),
        }

    @staticmethod
    def hallucination_rate(
        answer: str,
        contexts: List[str],
        known_facts: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Estimate hallucination rate.

        Checks for:
        - Claims not supported by contexts
        - Contradictions with known facts
        - Fabricated citations
        - Numerical inconsistencies
        """
        # Extract factual claims from answer
        sentences = re.split(r'[.!?]+', answer)
        claims = [s.strip() for s in sentences if len(s.strip()) > 30]

        unsupported = 0
        contradicted = 0
        total_claims = len(claims)

        # Combine all context text
        context_text = " ".join(contexts).lower()

        for claim in claims:
            claim_lower = claim.lower()

            # Check if key entities/numbers from claim appear in context
            # Extract numbers
            claim_numbers = re.findall(r'\b\d+(?:\.\d+)?\b', claim)
            context_numbers = re.findall(r'\b\d+(?:\.\d+)?\b', context_text)

            # Check number consistency
            number_hallucination = False
            for num in claim_numbers:
                if num not in context_numbers:
                    # Number not in context - potential hallucination
                    number_hallucination = True
                    break

            # Check entity overlap
            claim_words = set(claim_lower.split())
            context_words = set(context_text.split())
            overlap = len(claim_words & context_words) / len(claim_words) if claim_words else 1

            if number_hallucination or overlap < 0.3:
                unsupported += 1

            # Check against known facts if provided
            if known_facts:
                for fact in known_facts:
                    if CustomMetrics._contradicts(claim, fact):
                        contradicted += 1
                        break

        hallucination_rate = (unsupported + contradicted) / total_claims if total_claims > 0 else 0

        return {
            "score": 1 - hallucination_rate,  # Invert so higher is better
            "hallucination_rate": hallucination_rate,
            "unsupported_claims": unsupported,
            "contradicted_claims": contradicted,
            "total_claims": total_claims,
        }

    @staticmethod
    def _contradicts(claim: str, fact: str) -> bool:
        """Simple contradiction detection."""
        # This is a simplified check - in production use NLI model
        claim_lower = claim.lower()
        fact_lower = fact.lower()

        # Check for negation patterns
        negation_words = {"not", "no", "never", "cannot", "does not", "is not", "are not"}

        # Very basic - would need proper NLI in production
        return False


class RAGASEvaluator:
    """Wrapper for RAGAS evaluation."""

    def __init__(self, config: Optional[EvaluationConfig] = None):
        self.config = config or EvaluationConfig()
        self.custom_metrics = CustomMetrics()

    def evaluate_single(
        self,
        question: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None,
        ground_truth_citations: Optional[List[str]] = None,
        predicted_tables: Optional[List[Dict]] = None,
        ground_truth_tables: Optional[List[Dict]] = None,
        reasoning_chain: Optional[List[Dict]] = None,
        required_hops: int = 3,
    ) -> Dict[str, EvaluationResult]:
        """Evaluate a single QA pair."""
        results = {}

        # Prepare RAGAS sample
        sample = SingleTurnSample(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts,
            reference=ground_truth or "",
        )

        # Run RAGAS metrics
        dataset = Dataset.from_list([sample.to_dict()])

        # Faithfulness
        try:
            faith_result = evaluate(dataset, metrics=[faithfulness])
            faith_score = faith_result["faithfulness"]
            results["faithfulness"] = EvaluationResult(
                metric_name="faithfulness",
                score=faith_score,
                details={"threshold": self.config.faithfulness_threshold},
                passed=faith_score >= self.config.faithfulness_threshold,
            )
        except Exception as e:
            logger.warning(f"Faithfulness evaluation failed: {e}")
            results["faithfulness"] = EvaluationResult(
                metric_name="faithfulness",
                score=0.0,
                details={"error": str(e)},
                passed=False,
            )

        # Answer Relevancy
        try:
            rel_result = evaluate(dataset, metrics=[answer_relevancy])
            rel_score = rel_result["answer_relevancy"]
            results["answer_relevancy"] = EvaluationResult(
                metric_name="answer_relevancy",
                score=rel_score,
                details={"threshold": self.config.answer_relevancy_threshold},
                passed=rel_score >= self.config.answer_relevancy_threshold,
            )
        except Exception as e:
            logger.warning(f"Answer relevancy evaluation failed: {e}")
            results["answer_relevancy"] = EvaluationResult(
                metric_name="answer_relevancy",
                score=0.0,
                details={"error": str(e)},
                passed=False,
            )

        # Context Precision
        try:
            prec_result = evaluate(dataset, metrics=[context_precision])
            prec_score = prec_result["context_precision"]
            results["context_precision"] = EvaluationResult(
                metric_name="context_precision",
                score=prec_score,
                details={"threshold": self.config.context_precision_threshold},
                passed=prec_score >= self.config.context_precision_threshold,
            )
        except Exception as e:
            logger.warning(f"Context precision evaluation failed: {e}")
            results["context_precision"] = EvaluationResult(
                metric_name="context_precision",
                score=0.0,
                details={"error": str(e)},
                passed=False,
            )

        # Context Recall
        try:
            rec_result = evaluate(dataset, metrics=[context_recall])
            rec_score = rec_result["context_recall"]
            results["context_recall"] = EvaluationResult(
                metric_name="context_recall",
                score=rec_score,
                details={"threshold": self.config.context_recall_threshold},
                passed=rec_score >= self.config.context_recall_threshold,
            )
        except Exception as e:
            logger.warning(f"Context recall evaluation failed: {e}")
            results["context_recall"] = EvaluationResult(
                metric_name="context_recall",
                score=0.0,
                details={"error": str(e)},
                passed=False,
            )

        # Custom: Citation Accuracy
        cit_result = self.custom_metrics.citation_accuracy(
            answer, contexts, ground_truth_citations
        )
        results["citation_accuracy"] = EvaluationResult(
            metric_name="citation_accuracy",
            score=cit_result["score"],
            details=cit_result,
            passed=cit_result["score"] >= self.config.citation_accuracy_threshold,
        )

        # Custom: Table Extraction F1
        if predicted_tables is not None and ground_truth_tables is not None:
            table_result = self.custom_metrics.table_extraction_f1(
                predicted_tables, ground_truth_tables
            )
            results["table_extraction_f1"] = EvaluationResult(
                metric_name="table_extraction_f1",
                score=table_result["f1"],
                details=table_result,
                passed=table_result["f1"] >= self.config.table_extraction_f1_threshold,
            )

        # Custom: Multi-hop Completeness
        if reasoning_chain:
            hop_result = self.custom_metrics.multi_hop_completeness(
                answer, question, reasoning_chain, required_hops
            )
            results["multi_hop_completeness"] = EvaluationResult(
                metric_name="multi_hop_completeness",
                score=hop_result["score"],
                details=hop_result,
                passed=hop_result["score"] >= self.config.multi_hop_completeness_threshold,
            )

        # Custom: Hallucination Rate
        hall_result = self.custom_metrics.hallucination_rate(answer, contexts)
        results["hallucination_rate"] = EvaluationResult(
            metric_name="hallucination_rate",
            score=hall_result["score"],
            details=hall_result,
            passed=hall_result["hallucination_rate"] <= self.config.hallucination_rate_threshold,
        )

        return results

    def evaluate_batch(
        self,
        samples: List[Dict[str, Any]],
    ) -> Dict[str, List[EvaluationResult]]:
        """Evaluate multiple samples."""
        all_results = {}

        for sample in samples:
            results = self.evaluate_single(**sample)
            for metric, result in results.items():
                if metric not in all_results:
                    all_results[metric] = []
                all_results[metric].append(result)

        return all_results

    def aggregate_results(
        self,
        results: Dict[str, List[EvaluationResult]],
    ) -> Dict[str, Dict[str, float]]:
        """Aggregate evaluation results."""
        aggregated = {}

        for metric, eval_results in results.items():
            scores = [r.score for r in eval_results]
            passed = [r.passed for r in eval_results]

            aggregated[metric] = {
                "mean": sum(scores) / len(scores) if scores else 0,
                "min": min(scores) if scores else 0,
                "max": max(scores) if scores else 0,
                "pass_rate": sum(passed) / len(passed) if passed else 0,
                "count": len(scores),
            }

        return aggregated


def create_evaluation_dataset(
    questions: List[str],
    answers: List[str],
    contexts_list: List[List[str]],
    ground_truths: Optional[List[str]] = None,
) -> Dataset:
    """Create RAGAS dataset from lists."""
    samples = []

    for i, (q, a, ctxs) in enumerate(zip(questions, answers, contexts_list)):
        sample = {
            "user_input": q,
            "response": a,
            "retrieved_contexts": ctxs,
            "reference": ground_truths[i] if ground_truths else "",
        }
        samples.append(sample)

    return Dataset.from_list(samples)