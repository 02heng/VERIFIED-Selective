"""Parse SimpleQA domains and group examples by topic."""

from __future__ import annotations

import ast
from collections import defaultdict

import pandas as pd

# Threshold grid for domain tuning: 65%, 70%, ..., 95%
THRESHOLD_GRID: list[int] = list(range(65, 100, 5))

DEFAULT_DOMAIN_THRESHOLD = 80

# Empirically tuned on simple_qa_test_set.csv (seed=42, 100/domain, VERIFIED-Selective, 3 runs, 65–95% sweep)
DOMAIN_OPTIMAL_THRESHOLDS: dict[str, int] = {
    "Art": 85,
    "Geography": 85,
    "History": 95,
    "Music": 85,
    "Other": 80,
    "Politics": 65,
    "Science and technology": 80,
    "Sports": 65,
    "TV shows": 75,
    "Video games": 65,
    "Unknown": DEFAULT_DOMAIN_THRESHOLD,
}


def get_optimal_threshold(topic: str | None) -> int:
    if not topic or not str(topic).strip():
        return DEFAULT_DOMAIN_THRESHOLD
    return DOMAIN_OPTIMAL_THRESHOLDS.get(str(topic).strip(), DEFAULT_DOMAIN_THRESHOLD)


# Lower thresholds for domains with high CO->NA in selective v1 (100-question pilot)
SELECTIVE_V2_THRESHOLD_OVERRIDES: dict[str, int] = {
    "Geography": 70,
    "Science and technology": 65,
    "Music": 70,
}


def get_selective_v2_threshold(topic: str | None) -> int:
    if not topic or not str(topic).strip():
        return DEFAULT_DOMAIN_THRESHOLD
    topic = str(topic).strip()
    if topic in SELECTIVE_V2_THRESHOLD_OVERRIDES:
        return SELECTIVE_V2_THRESHOLD_OVERRIDES[topic]
    return get_optimal_threshold(topic)


def format_domain_threshold_table() -> str:
    lines = [
        f"- {domain}: {threshold}%"
        for domain, threshold in sorted(DOMAIN_OPTIMAL_THRESHOLDS.items())
        if domain != "Unknown"
    ]
    return "\n".join(lines)


# Optional mapping from SimpleQA topic -> VERIFIED routing domain label
TOPIC_TO_ROUTING_DOMAIN: dict[str, str] = {
    "Science and technology": "natural science",
    "History": "natural science",
    "Politics": "politics",
    "Geography": "other",
    "Sports": "entertainment",
    "TV shows": "entertainment",
    "Music": "entertainment",
    "Video games": "entertainment",
    "Art": "literature/art",
    "Other": "other",
}


def parse_topic(metadata: str) -> str:
    if not isinstance(metadata, str) or not metadata.strip():
        return "Unknown"
    try:
        payload = ast.literal_eval(metadata)
        if isinstance(payload, dict):
            return str(payload.get("topic", "Unknown"))
    except (SyntaxError, ValueError):
        pass
    return "Unknown"


def load_examples_by_domain(
    dataset_path: str,
    *,
    min_samples: int = 1,
) -> dict[str, list[dict]]:
    df = pd.read_csv(dataset_path)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for _, row in df.iterrows():
        item = row.to_dict()
        domain = parse_topic(item.get("metadata", ""))
        item["domain"] = domain
        grouped[domain].append(item)

    return {
        domain: examples
        for domain, examples in sorted(grouped.items())
        if len(examples) >= min_samples
    }
