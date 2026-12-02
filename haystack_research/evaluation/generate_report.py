#!/usr/bin/env python
"""
Evaluation Report Generator.

Generates HTML report from evaluation results.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any, Optional


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Haystack Research Assistant - Evaluation Report</title>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 0; padding: 20px; background: #f5f5f5; }
        .container { max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        h1 { color: #1a1a2e; border-bottom: 3px solid #4f46e5; padding-bottom: 10px; }
        h2 { color: #374151; margin-top: 30px; }
        .summary-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 20px; margin: 20px 0; }
        .metric-card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 20px; }
        .metric-card.pass { border-left: 4px solid #10b981; }
        .metric-card.fail { border-left: 4px solid #ef4444; }
        .metric-name { font-weight: 600; color: #374151; margin-bottom: 8px; }
        .metric-score { font-size: 2.5em; font-weight: 700; color: #1a1a2e; }
        .metric-threshold { color: #6b7280; font-size: 0.9em; margin-top: 4px; }
        .metric-pass-rate { color: #6b7280; font-size: 0.9em; margin-top: 4px; }
        .status-badge { display: inline-block; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; font-weight: 600; margin-top: 8px; }
        .status-pass { background: #d1fae5; color: #065f46; }
        .status-fail { background: #fee2e2; color: #991b1b; }
        table { width: 100%; border-collapse: collapse; margin: 20px 0; }
        th, td { padding: 12px; text-align: left; border-bottom: 1px solid #e2e8f0; }
        th { background: #f8fafc; font-weight: 600; color: #374151; }
        tr:hover { background: #f8fafc; }
        .chart-container { height: 300px; margin: 20px 0; }
        .details { margin-top: 30px; }
        .sample-detail { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 15px; margin: 10px 0; }
        .sample-question { font-weight: 600; margin-bottom: 8px; }
        .sample-metrics { display: flex; flex-wrap: wrap; gap: 10px; }
        .sample-metric { background: white; padding: 8px 12px; border-radius: 6px; border: 1px solid #e2e8f0; font-size: 0.9em; }
        .sample-metric.pass { border-color: #10b981; }
        .sample-metric.fail { border-color: #ef4444; }
        .comparison { margin-top: 30px; }
        .comparison-table th { background: #eff6ff; }
        .improved { color: #10b981; }
        .regressed { color: #ef4444; }
    </style>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
</head>
<body>
    <div class="container">
        <h1>🔬 Haystack Research Assistant - Evaluation Report</h1>
        <p>Generated on: {{ timestamp }}</p>
        <p>Samples evaluated: {{ samples }}</p>

        <h2>📊 Summary</h2>
        <div class="summary-grid">
            {% for metric, stats in metrics.items() %}
            <div class="metric-card {{ 'pass' if (metric == 'hallucination_rate' and stats.mean <= thresholds[metric]) or (metric != 'hallucination_rate' and stats.mean >= thresholds[metric]) else 'fail' }}">
                <div class="metric-name">{{ metric_names[metric] }}</div>
                <div class="metric-score">{{ "%.3f"|format(stats.mean) }}</div>
                <div class="metric-threshold">Threshold: {{ "%.3f"|format(thresholds[metric]) }}</div>
                <div class="metric-pass-rate">Pass Rate: {{ "%.1f%%"|format(stats.pass_rate * 100) }}</div>
                <span class="status-badge {{ 'status-pass' if (metric == 'hallucination_rate' and stats.mean <= thresholds[metric]) or (metric != 'hallucination_rate' and stats.mean >= thresholds[metric]) else 'status-fail' }}">
                    {{ 'PASS' if (metric == 'hallucination_rate' and stats.mean <= thresholds[metric]) or (metric != 'hallucination_rate' and stats.mean >= thresholds[metric]) else 'FAIL' }}
                </span>
            </div>
            {% endfor %}
        </div>

        <h2>📈 Metric Trends</h2>
        <div class="chart-container">
            <canvas id="metricsChart"></canvas>
        </div>

        {% if comparison %}
        <h2>📊 Comparison with Baseline</h2>
        <table class="comparison-table">
            <thead>
                <tr>
                    <th>Metric</th>
                    <th>Current</th>
                    <th>Baseline</th>
                    <th>Change</th>
                    <th>Status</th>
                </tr>
            </thead>
            <tbody>
                {% for metric, comp in comparison.items() %}
                <tr>
                    <td>{{ metric_names[metric] }}</td>
                    <td>{{ "%.3f"|format(comp.current) }}</td>
                    <td>{{ "%.3f"|format(comp.baseline) }}</td>
                    <td class="{{ 'improved' if comp.change >= 0 else 'regressed' }}">
                        {{ "%+.3f"|format(comp.change) }}
                    </td>
                    <td>{{ '✅ Improved' if comp.change >= 0 else '❌ Regressed' }}</td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
        {% endif %}

        <h2>📋 Sample Details</h2>
        <div class="details">
            {% for i, sample in enumerate(details) %}
            <div class="sample-detail">
                <div class="sample-question">Sample {{ i+1 }}: {{ sample.question[:100] }}...</div>
                <div class="sample-metrics">
                    {% for metric, result in sample.metrics.items() %}
                    <span class="sample-metric {{ 'pass' if result.passed else 'fail' }}">
                        {{ metric_names[metric] }}: {{ "%.3f"|format(result.score) }} {{ '✅' if result.passed else '❌' }}
                    </span>
                    {% endfor %}
                </div>
            </div>
            {% endfor %}
        </div>
    </div>

    <script>
        // Metrics chart
        const ctx = document.getElementById('metricsChart').getContext('2d');
        const metrics = {{ metrics|tojson }};
        const thresholds = {{ thresholds|tojson }};
        const metricNames = {{ metric_names|tojson }};

        const labels = Object.keys(metrics).map(k => metricNames[k]);
        const data = Object.values(metrics).map(m => m.mean);
        const thresholdData = Object.keys(metrics).map(k => thresholds[k]);
        const colors = Object.keys(metrics).map(k => {
            const m = metrics[k];
            const t = thresholds[k];
            if (k === 'hallucination_rate') {
                return m.mean <= t ? '#10b981' : '#ef4444';
            }
            return m.mean >= t ? '#10b981' : '#ef4444';
        });

        new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: 'Score',
                        data: data,
                        backgroundColor: colors,
                        borderColor: colors.map(c => c + 'CC'),
                        borderWidth: 1,
                    },
                    {
                        label: 'Threshold',
                        data: thresholdData,
                        type: 'line',
                        borderColor: '#6b7280',
                        borderWidth: 2,
                        borderDash: [5, 5],
                        fill: false,
                        pointRadius: 0,
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: true, position: 'top' },
                    title: { display: true, text: 'Evaluation Metrics vs Thresholds' }
                },
                scales: {
                    y: { beginAtZero: true, max: 1, title: { display: true, text: 'Score' } }
                }
            }
        });
    </script>
</body>
</html>
"""


def generate_report(
    results_path: str,
    output_path: str,
    baseline_path: Optional[str] = None,
) -> None:
    """Generate HTML evaluation report."""
    from jinja2 import Template
    from datetime import datetime

    with open(results_path) as f:
        results = json.load(f)

    # Load baseline if provided
    baseline = None
    comparison = None
    if baseline_path and Path(baseline_path).exists():
        with open(baseline_path) as f:
            baseline = json.load(f)

        # Compare
        comparison = {}
        for metric, stats in results.get("metrics", {}).items():
            if metric in baseline.get("metrics", {}):
                current = stats.get("mean", 0)
                base = baseline["metrics"][metric].get("mean", 0)
                comparison[metric] = {
                    "current": current,
                    "baseline": base,
                    "change": current - base,
                }

    # Metric display names
    metric_names = {
        "faithfulness": "Faithfulness",
        "answer_relevancy": "Answer Relevancy",
        "context_precision": "Context Precision",
        "context_recall": "Context Recall",
        "citation_accuracy": "Citation Accuracy",
        "table_extraction_f1": "Table Extraction F1",
        "multi_hop_completeness": "Multi-hop Completeness",
        "hallucination_rate": "Hallucination Rate (lower better)",
    }

    # Thresholds
    thresholds = {
        "faithfulness": 0.85,
        "answer_relevancy": 0.80,
        "context_precision": 0.75,
        "context_recall": 0.75,
        "citation_accuracy": 0.90,
        "table_extraction_f1": 0.80,
        "multi_hop_completeness": 0.70,
        "hallucination_rate": 0.05,
    }

    # Prepare sample details (limit to first 20)
    details = []
    for i in range(min(20, len(results.get("details", {}).get("faithfulness", [])))):
        sample_metrics = {}
        for metric in results.get("details", {}):
            if i < len(results["details"][metric]):
                sample_metrics[metric] = results["details"][metric][i]
        details.append({
            "question": f"Sample {i+1}",
            "metrics": sample_metrics,
        })

    # Render template
    template = Template(HTML_TEMPLATE)
    html = template.render(
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        samples=results.get("samples", 0),
        metrics=results.get("metrics", {}),
        thresholds=thresholds,
        metric_names=metric_names,
        comparison=comparison,
        details=details,
    )

    with open(output_path, "w") as f:
        f.write(html)

    print(f"Report generated: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate evaluation report")
    parser.add_argument("--results", required=True, help="Path to evaluation results JSON")
    parser.add_argument("--output", required=True, help="Output HTML path")
    parser.add_argument("--compare-with", help="Baseline results to compare with")

    args = parser.parse_args()

    generate_report(args.results, args.output, args.compare_with)


if __name__ == "__main__":
    main()