"""Column importance scoring for app telemetry.

Implements the Data Preparation stage described in the paper:
- Computes statistical profiles for each metadata column (null ratio, distinct count, etc.)
- Uses an LLM to assign an importance score (1-5) based on business relevance
- Excludes columns below a calibrated threshold
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass
class ColumnStats:
    column_name: str
    null_ratio: float
    distinct_count: int
    total_count: int
    sample_values: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "column_name": self.column_name,
            "null_ratio": round(self.null_ratio, 4),
            "distinct_count": self.distinct_count,
            "total_count": self.total_count,
            "sample_values": self.sample_values[:5],
        }


def compute_column_stats(tracking_logs: list[dict[str, Any]]) -> list[ColumnStats]:
    column_values: dict[str, list[str]] = {}
    total = len(tracking_logs)

    for log in tracking_logs:
        tags = log.get("event_tags", {})
        for key, value in tags.items():
            if key not in column_values:
                column_values[key] = []
            column_values[key].append(str(value) if value is not None else "")

    stats_list = []
    for col_name, values in column_values.items():
        null_count = sum(1 for v in values if v == "" or v is None)
        null_ratio = null_count / total
        distinct_values = list(set(values))
        sample_vals = distinct_values[:5]
        stats_list.append(
            ColumnStats(
                column_name=col_name,
                null_ratio=null_ratio,
                distinct_count=len(distinct_values),
                total_count=total,
                sample_values=sample_vals,
            )
        )

    return sorted(stats_list, key=lambda s: s.distinct_count, reverse=True)


def build_importance_prompt(
    column_stats: list[ColumnStats],
    industry: str,
    business_taxonomy: list[str],
) -> str:
    stats_json = json.dumps([s.to_dict() for s in column_stats], indent=2)
    taxonomy_json = json.dumps(business_taxonomy, indent=2)

    return f"""
# Task
Evaluate the business importance of each metadata column from telemetry data of a {industry} application.

## Business Taxonomy
These are the key business features of the application:
{taxonomy_json}

## Column Statistics
Each column has statistics including null ratio, distinct count, and sample values.
{stats_json}

## Instructions (STRICT)
- Score each column on a scale of **1 to 5** based on how useful it is for understanding user behavior and mapping to business features.
- Score **5**: Highly relevant, directly indicates business actions (e.g., page_title, button_text, url_path).
- Score **4**: Very relevant, provides important context (e.g., category, item_id, form_name).
- Score **3**: Moderately relevant, sometimes useful (e.g., duration, position, count).
- Score **2**: Low relevance, mostly technical or transient (e.g., app_version, os_version).
- Score **1**: Irrelevant, purely technical identifiers or noise (e.g., session_id, device_id, UUIDs, request_id).
- Columns with very high cardinality (UUIDs, random tokens) should score low.
- Columns with high null ratio (>80%) should score lower.

## Output Format (STRICT)
- Return **only a JSON object** where keys are column names and values are integer scores (1-5).
- Do not output any comments, explanations, or additional text.
"""


def score_column_importance(
    tracking_logs: list[dict[str, Any]],
    industry: str,
    business_taxonomy: list[str],
    llm_client: Any,
    random_seed: int,
    threshold: float = 3.0,
) -> tuple[int, list[str], dict[str, int]]:
    column_stats = compute_column_stats(tracking_logs)
    prompt = build_importance_prompt(column_stats, industry, business_taxonomy)

    seed, llm_output = llm_client.generate(prompt, random_seed)

    inner = llm_output.strip()
    if inner.startswith("```"):
        inner = inner[inner.find("\n") + 1 :]
    if inner.endswith("```"):
        inner = inner[: inner.rfind("```")]
    scores = json.loads(inner.strip())

    column_scores = {col: int(score) for col, score in scores.items()}

    important_columns = [
        col for col, score in column_scores.items() if score >= threshold
    ]

    return seed, important_columns, column_scores


def filter_tracking_logs_by_columns(
    tracking_logs: list[dict[str, Any]],
    important_columns: list[str],
) -> list[dict[str, Any]]:
    filtered_logs = []
    for log in tracking_logs:
        filtered_tags = {
            k: v for k, v in log.get("event_tags", {}).items()
            if k in important_columns
        }
        filtered_log = dict(log)
        filtered_log["event_tags"] = filtered_tags
        filtered_logs.append(filtered_log)
    return filtered_logs
