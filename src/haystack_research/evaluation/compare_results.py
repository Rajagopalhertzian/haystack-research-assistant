#!/usr/bin/env python
"""
Compare Evaluation Results.

Compares current results with baseline and exits with error if regression > threshold.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def compare_results(
    current_path: str,
    baseline_path: str,
    threshold: float = 0.02,
) -> bool:
    """Compare current results with baseline."""
    with open(current_path) as f:
        current = json.load(f)

    with open(baseline_path) as f:
        baseline = json.load(f)

    print("\n=== Results Comparison ===")
    print(f"{'Metric':<35} {'Current':>10} {'Baseline':>10} {'Change':>10} {'Status':<10}")
    print("-" * 80)

    has_regression = False

    for metric, stats in current.get("metrics", {}).items():
        if metric not in baseline.get("metrics", {}):
            print(f"{metric:<35} {'N/A':>10} {'N/A':>10} {'N/A':>10} {'NEW':<10}")
            continue

        current_mean = stats.get("mean", 0)
        baseline_mean = baseline["metrics"][metric].get("mean", 0)
        change = current_mean - baseline_mean

        # For hallucination rate, negative change is good
        if metric == "hallucination_rate":
            regressed = change > threshold
        else:
            regressed = change < -threshold

        status = "REGRESSION" if regressed else ("IMPROVED" if abs(change) > threshold else "STABLE")

        if regressed:
            has_regression = True

        change_str = f"{change:+.4f}"
        print(f"{metric:<35} {current_mean:>10.4f} {baseline_mean:>10.4f} {change_str:>10} {status:<10}")

    return not has_regression


def main():
    parser = argparse.ArgumentParser(description="Compare evaluation results")
    parser.add_argument("--current", required=True, help="Current results JSON")
    parser.add_argument("--baseline", required=True, help="Baseline results JSON")
    parser.add_argument("--threshold", type=float, default=0.02, help="Regression threshold")

    args = parser.parse_args()

    passed = compare_results(args.current, args.baseline, args.threshold)

    if passed:
        print("\n✅ No significant regressions detected!")
        sys.exit(0)
    else:
        print("\n❌ Significant regression detected!")
        sys.exit(1)


if __name__ == "__main__":
    main()