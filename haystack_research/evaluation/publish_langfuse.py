#!/usr/bin/env python
"""
Publish Evaluation Results to Langfuse.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime


def publish_to_langfuse(
    results_path: str,
    run_name: str,
    public_key: str,
    secret_key: str,
    host: str = "https://cloud.langfuse.com",
) -> bool:
    """Publish evaluation results to Langfuse."""
    try:
        from langfuse import Langfuse
    except ImportError:
        print("Langfuse not installed, skipping")
        return True

    with open(results_path) as f:
        results = json.load(f)

    client = Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        host=host,
    )

    # Create a trace for the evaluation run
    trace = client.trace(
        name=run_name,
        input={"evaluation_type": "nightly"},
        output={"summary": results.get("metrics", {})},
        metadata={
            "samples": results.get("samples", 0),
            "timestamp": datetime.now().isoformat(),
        },
        tags=["evaluation", "nightly"],
    )

    # Add scores for each metric
    for metric, stats in results.get("metrics", {}).items():
        client.score(
            trace_id=trace.id,
            name=metric,
            value=stats.get("mean", 0),
            comment=f"Pass rate: {stats.get('pass_rate', 0):.1%}",
        )

    # Add detailed scores as spans
    for i in range(min(10, len(results.get("details", {}).get("faithfulness", [])))):
        sample_metrics = {}
        for metric in results.get("details", {}):
            if i < len(results["details"][metric]):
                sample_metrics[metric] = results["details"][metric][i]

        client.span(
            trace_id=trace.id,
            name=f"sample_{i+1}",
            output=sample_metrics,
        )

    client.flush()
    print(f"Published to Langfuse: {trace.id}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Publish to Langfuse")
    parser.add_argument("--results", required=True, help="Evaluation results JSON")
    parser.add_argument("--run-name", required=True, help="Run name")
    parser.add_argument("--public-key", required=True, help="Langfuse public key")
    parser.add_argument("--secret-key", required=True, help="Langfuse secret key")
    parser.add_argument("--host", default="https://cloud.langfuse.com", help="Langfuse host")

    args = parser.parse_args()

    success = publish_to_langfuse(
        args.results,
        args.run_name,
        args.public_key,
        args.secret_key,
        args.host,
    )

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()