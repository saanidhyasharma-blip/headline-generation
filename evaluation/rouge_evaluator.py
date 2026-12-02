"""ROUGE Metric Evaluation Module and Plotly Visualizations.

Computes ROUGE-1, ROUGE-2, and ROUGE-L (Precision, Recall, F1) between a
reference headline and generated candidate headlines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import plotly.graph_objects as go
from rouge_score import rouge_scorer


@dataclass
class RougeMetricDetail:
    """Precision, Recall, and F1 score (0 to 100%) for a single ROUGE variant."""

    metric_name: str
    precision: float
    recall: float
    f1: float


@dataclass
class RougeEvaluationReport:
    """Complete ROUGE evaluation report comparing candidate vs. reference headline."""

    reference_headline: str
    candidate_headline: str
    scores: Dict[str, RougeMetricDetail]


def evaluate_headline_rouge(
    reference_headline: str,
    candidate_headline: str,
) -> RougeEvaluationReport:
    """Compute ROUGE-1, ROUGE-2, and ROUGE-L scores using Porter stemming."""
    if not reference_headline.strip() or not candidate_headline.strip():
        raise ValueError("Both reference and candidate headlines must be non-empty.")

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True,
    )
    raw_scores = scorer.score(reference_headline.strip(), candidate_headline.strip())

    label_map = {
        "rouge1": "ROUGE-1",
        "rouge2": "ROUGE-2",
        "rougeL": "ROUGE-L",
    }

    details: Dict[str, RougeMetricDetail] = {}
    for key, label in label_map.items():
        score_obj = raw_scores[key]
        details[label] = RougeMetricDetail(
            metric_name=label,
            precision=round(score_obj.precision * 100, 2),
            recall=round(score_obj.recall * 100, 2),
            f1=round(score_obj.fmeasure * 100, 2),
        )

    return RougeEvaluationReport(
        reference_headline=reference_headline.strip(),
        candidate_headline=candidate_headline.strip(),
        scores=details,
    )


def create_rouge_bar_chart(report: RougeEvaluationReport) -> go.Figure:
    """Create a dark-themed grouped Plotly bar chart for ROUGE Precision/Recall/F1."""
    metrics = ["ROUGE-1", "ROUGE-2", "ROUGE-L"]
    precisions = [report.scores[m].precision for m in metrics]
    recalls = [report.scores[m].recall for m in metrics]
    f1_scores = [report.scores[m].f1 for m in metrics]

    fig = go.Figure(
        data=[
            go.Bar(
                name="Precision (%)",
                x=metrics,
                y=precisions,
                marker_color="#38bdf8",
                text=[f"{v:.1f}%" for v in precisions],
                textposition="outside",
            ),
            go.Bar(
                name="Recall (%)",
                x=metrics,
                y=recalls,
                marker_color="#818cf8",
                text=[f"{v:.1f}%" for v in recalls],
                textposition="outside",
            ),
            go.Bar(
                name="F1 Score (%)",
                x=metrics,
                y=f1_scores,
                marker_color="#a855f7",
                text=[f"{v:.1f}%" for v in f1_scores],
                textposition="outside",
            ),
        ]
    )

    fig.update_layout(
        barmode="group",
        title="ROUGE Evaluation Breakdown (Precision, Recall & F1)",
        yaxis=dict(
            title="Score (%)",
            range=[0, 112],
            gridcolor="rgba(148, 163, 184, 0.15)",
        ),
        xaxis=dict(title="ROUGE Metric"),
        plot_bgcolor="rgba(15, 23, 42, 0.6)",
        paper_bgcolor="rgba(0, 0, 0, 0)",
        font=dict(color="#e2e8f0", family="Inter, sans-serif"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=30, t=70, b=40),
        height=400,
    )
    return fig


def create_multi_style_rouge_chart(
    reference_headline: str,
    style_headlines: List[Dict[str, str]],
) -> go.Figure:
    """Compare F1 scores across all generated headline styles against a reference."""
    style_names: List[str] = []
    r1_f1: List[float] = []
    r2_f1: List[float] = []
    rl_f1: List[float] = []

    for item in style_headlines:
        report = evaluate_headline_rouge(reference_headline, item["headline"])
        style_names.append(item["style_name"].replace(" Headline", ""))
        r1_f1.append(report.scores["ROUGE-1"].f1)
        r2_f1.append(report.scores["ROUGE-2"].f1)
        rl_f1.append(report.scores["ROUGE-L"].f1)

    fig = go.Figure(
        data=[
            go.Bar(name="ROUGE-1 F1", x=style_names, y=r1_f1, marker_color="#38bdf8"),
            go.Bar(name="ROUGE-2 F1", x=style_names, y=r2_f1, marker_color="#6366f1"),
            go.Bar(name="ROUGE-L F1", x=style_names, y=rl_f1, marker_color="#c084fc"),
        ]
    )

    fig.update_layout(
        barmode="group",
        title="All Generated Styles vs. Reference Headline (F1 %)",
        yaxis=dict(
            title="F1 Score (%)",
            range=[0, 108],
            gridcolor="rgba(148, 163, 184, 0.15)",
        ),
        xaxis=dict(title="Headline Style"),
        plot_bgcolor="rgba(15, 23, 42, 0.6)",
        paper_bgcolor="rgba(0, 0, 0, 0)",
        font=dict(color="#e2e8f0", family="Inter, sans-serif"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=30, t=70, b=50),
        height=390,
    )
    return fig

