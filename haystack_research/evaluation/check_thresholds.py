#!/usr/bin/env python
"""
Threshold Checker for Evaluation Results.

Exits with non-zero code if any metric fails threshold.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def check_thresholds(results_path: str, thresholds: Dict[str, float]) -> bool:
    """Check if evaluation results meet thresholds."""
    with open(results_path) as f:
        results = json.load(f)

    all_passed = True

    print("\n=== Threshold Check ===")
    for metric, threshold in thresholds.items():
        if metric not in results.get("metrics", {}):
            print(f"⚠️  {metric}: NOT FOUND in results")
            continue

        stats = results["metrics"][metric]
        mean_score = stats.get("mean", 0)
        pass_rate = stats.get("pass_rate", 0)

        # For hallucination rate, lower is better
        if metric == "hallucination_rate":
            passed = mean_score <= threshold
        else:
            passed = mean_score >= threshold

        status = "✅" if passed else "❌"
        print(f"{status} {metric}: {mean_score:.3f} (threshold: {threshold:.3f}, pass_rate: {pass_rate:.1%})")

        if not passed:
            all_passed = False

    return all_passed


def main():
    parser = argparse.ArgumentParser(description="Check evaluation thresholds")
    parser.add_argument("--results", required=True, help="Path to evaluation results JSON")
    parser.add_argument("--faithfulness", type=float, default=0.85)
    parser.add_argument("--citation-accuracy", type=float, default=0.90)
    parser.add_argument("--answer-relevancy", type=float, default=0.80)
    parser.add_argument("--context-precision", type=float, default=0.75)
    parser.add_argument("--context-recall", type=float, default=0.75)
    parser.add_argument("--table-extraction-f1", type=float, default=0.80)
    parser.add_argument("--multi-hop-completeness", type=float, default=0.70)
    parser.add_argument("--hallucination-rate", type=float, default=0.05)

    args = parser.parse_args()

    thresholds = {
        "faithfulness": args.faithfulness,
        "citation_accuracy": args.citation_accuracy,
        "answer_relevancy": args.answer_relevancy,
        "context_precision": args.context_precision,
        "context_recall": args.context_recall,
        "table_extraction_f1": args.table_extraction_f1,
        "multi_hop_completeness": args.multi_hop_completeness,
        "hallucination_rate": args.hallucination_rate,
    }

    passed = check_thresholds(args.results, thresholds)

    if passed:
        print("\n✅ All thresholds passed!")
        sys.exit(0)
    else:
        print("\n❌ Some thresholds failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()