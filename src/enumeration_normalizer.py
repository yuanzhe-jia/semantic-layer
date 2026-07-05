"""Enumeration normalization for app telemetry.

Implements the Data Preparation stage described in the paper:
- Tokenizes enumeration values using common delimiters
- Detects random strings (UUIDs, session tokens, request IDs) via entropy + pattern recognition
- Replaces transient identifiers with a mask symbol (*)
- Consolidates enumerations with identical masked patterns via regex rules
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any


DEFAULT_DELIMITERS = r"[\/_\-\.\s]+"

UUID_PATTERN = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)
HEX_LONG_PATTERN = re.compile(r"^[0-9a-f]{16,}$", re.IGNORECASE)
NUMERIC_ID_PATTERN = re.compile(r"^\d{6,}$")
RANDOM_TOKEN_PATTERN = re.compile(
    r"^[a-zA-Z0-9_\-]{20,}$",
)


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    length = len(s)
    entropy = 0.0
    for count in counts.values():
        p = count / length
        entropy -= p * math.log2(p)
    return entropy


def is_random_string(value: str) -> bool:
    if not value:
        return False

    if UUID_PATTERN.match(value):
        return True

    if HEX_LONG_PATTERN.match(value) and len(value) >= 20:
        return True

    if NUMERIC_ID_PATTERN.match(value):
        return True

    if RANDOM_TOKEN_PATTERN.match(value):
        alpha_ratio = sum(c.isalpha() for c in value) / len(value) if value else 0
        digit_ratio = sum(c.isdigit() for c in value) / len(value) if value else 0
        if alpha_ratio > 0.3 and digit_ratio > 0.2 and len(value) >= 20:
            return True

    entropy = shannon_entropy(value)
    if len(value) >= 20 and entropy > 4.0:
        alnum_ratio = sum(c.isalnum() for c in value) / len(value)
        if alnum_ratio > 0.9 and not any(c in value for c in "/._- "):
            return True

    return False


def tokenize_value(value: str, delimiters: str = DEFAULT_DELIMITERS) -> list[str]:
    if not value:
        return []
    tokens = re.split(delimiters, value)
    return [t for t in tokens if t]


def mask_random_tokens(tokens: list[str]) -> list[str]:
    masked = []
    for token in tokens:
        if is_random_string(token):
            masked.append("*")
        else:
            masked.append(token)
    return masked


def normalize_value(value: str, delimiters: str = DEFAULT_DELIMITERS) -> str:
    if not value:
        return value

    if is_random_string(value):
        return "*"

    tokens = tokenize_value(value, delimiters)
    masked_tokens = mask_random_tokens(tokens)
    return "/".join(masked_tokens) if masked_tokens else value


def collect_column_values(
    tracking_logs: list[dict[str, Any]],
    important_columns: list[str],
) -> dict[str, list[str]]:
    column_values: dict[str, list[str]] = {}

    for log in tracking_logs:
        tags = log.get("event_tags", {})
        for col in important_columns:
            if col in tags and tags[col] is not None:
                if col not in column_values:
                    column_values[col] = []
                column_values[col].append(str(tags[col]))

    return column_values


def build_consolidation_rules(column_values: dict[str, list[str]]) -> dict[str, list[tuple[str, str]]]:
    rules: dict[str, list[tuple[str, str]]] = {}

    for col, values in column_values.items():
        normalized_map: dict[str, str] = {}
        col_rules: list[tuple[str, str]] = []

        for val in values:
            normalized = normalize_value(val)
            if normalized != val and normalized not in normalized_map:
                normalized_map[normalized] = val
                pattern = re.escape(val).replace(r"\*", ".*")
                col_rules.append((pattern, normalized))

        if col_rules:
            rules[col] = col_rules

    return rules


def consolidate_value(value: str, rules: list[tuple[str, str]]) -> str:
    for pattern, replacement in rules:
        if re.fullmatch(pattern, value):
            return replacement
    return normalize_value(value)


def normalize_tracking_logs(
    tracking_logs: list[dict[str, Any]],
    important_columns: list[str],
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    column_values = collect_column_values(tracking_logs, important_columns)
    consolidation_rules = build_consolidation_rules(column_values)

    normalized_logs = []
    for log in tracking_logs:
        log_copy = dict(log)
        tags = dict(log.get("event_tags", {}))

        for col in important_columns:
            if col in tags and tags[col] is not None:
                rules = consolidation_rules.get(col, [])
                tags[col] = consolidate_value(str(tags[col]), rules)

        log_copy["event_tags"] = tags
        normalized_logs.append(log_copy)

    return normalized_logs, column_values


def deduplicate_tracking_logs(tracking_logs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique = []

    for log in tracking_logs:
        key_parts = [log.get("event_name", "")]
        tags = log.get("event_tags", {})
        for k in sorted(tags.keys()):
            key_parts.append(f"{k}={tags[k]}")
        key = "|".join(key_parts)

        if key not in seen:
            seen.add(key)
            unique.append(log)

    return unique
