"""Per-domain sampling utilities for threshold studies."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

from domain_utils import load_examples_by_domain as load_en_by_domain
from domain_utils import parse_topic
from domain_utils_zh import load_chinese_dataset, normalize_chinese_row


def sample_size_for_domain(pool_size: int, *, target: int = 100, fallback: int = 50) -> int:
    if pool_size >= target:
        return target
    if pool_size >= fallback:
        return fallback
    return pool_size


def sample_per_domain(
    grouped: dict[str, list[dict]],
    *,
    seed: int,
    target: int = 100,
    fallback: int = 50,
) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    sampled: dict[str, list[dict]] = {}
    for domain in sorted(grouped):
        pool = grouped[domain]
        n = sample_size_for_domain(len(pool), target=target, fallback=fallback)
        sampled[domain] = rng.sample(pool, n)
    return sampled


def load_english_grouped(dataset_path: str, *, min_pool: int = 50) -> dict[str, list[dict]]:
    df = pd.read_csv(dataset_path)
    grouped: dict[str, list[dict]] = {}
    for _, row in df.iterrows():
        item = row.to_dict()
        domain = parse_topic(item.get("metadata", ""))
        item["domain"] = domain
        grouped.setdefault(domain, []).append(item)
    return {
        domain: items
        for domain, items in sorted(grouped.items())
        if len(items) >= min_pool and domain != "Unknown"
    }


def load_chinese_grouped(dataset_path: str, *, min_pool: int = 50) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for item in load_chinese_dataset(dataset_path):
        domain = item["domain"]
        grouped.setdefault(domain, []).append(item)
    return {
        domain: items
        for domain, items in sorted(grouped.items())
        if len(items) >= min_pool and domain != "未知"
    }


def save_sampling_manifest(
    sampled: dict[str, list[dict]],
    path: str | Path,
    *,
    locale: str,
    seed: int,
    target: int,
    fallback: int,
) -> None:
    manifest = {
        "locale": locale,
        "seed": seed,
        "target_per_domain": target,
        "fallback_per_domain": fallback,
        "domains": {
            domain: {
                "sample_size": len(examples),
                "pool_size_note": len(examples),
            }
            for domain, examples in sampled.items()
        },
        "total_questions": sum(len(v) for v in sampled.values()),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
