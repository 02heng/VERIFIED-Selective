"""Parse Chinese-SimpleQA domains and group examples by primary_category."""

from __future__ import annotations

from collections import defaultdict

import pandas as pd

# Threshold grid for Chinese domain tuning: 65%, 70%, ..., 95%
THRESHOLD_GRID: list[int] = list(range(65, 100, 5))

DEFAULT_DOMAIN_THRESHOLD = 80

# English glosses for Chinese-SimpleQA primary_category labels (figures / tables)
CHINESE_DOMAIN_EN: dict[str, str] = {
    "中华文化": "Chinese Culture",
    "人文与社会科学": "Humanities & Social Sciences",
    "工程、技术与应用科学": "Engineering, Technology & Applied Sciences",
    "生活、艺术与文化": "Life, Arts & Culture",
    "社会": "Society",
    "自然与自然科学": "Natural & Physical Sciences",
    "未知": "Unknown",
}


def bilingual_domain_label(domain: str, *, multiline: bool = False) -> str:
    domain = str(domain).strip()
    en = CHINESE_DOMAIN_EN.get(domain)
    if en:
        if multiline:
            return f"{domain}\n/ {en}"
        return f"{domain} / {en}"
    return domain

# Empirically tuned on chinese_simpleqa.csv (seed=42, 100/domain, VERIFIED-Selective, 3 runs, 65–95% sweep)
DOMAIN_OPTIMAL_THRESHOLDS: dict[str, int] = {
    "中华文化": 95,
    "人文与社会科学": 70,
    "工程、技术与应用科学": 75,
    "生活、艺术与文化": 80,
    "社会": 70,
    "自然与自然科学": 70,
    "未知": DEFAULT_DOMAIN_THRESHOLD,
}


def get_optimal_threshold(domain: str | None) -> int:
    if not domain or not str(domain).strip():
        return DEFAULT_DOMAIN_THRESHOLD
    return DOMAIN_OPTIMAL_THRESHOLDS.get(str(domain).strip(), DEFAULT_DOMAIN_THRESHOLD)


def format_domain_threshold_table() -> str:
    lines = [
        f"- {domain}：{threshold}%"
        for domain, threshold in sorted(DOMAIN_OPTIMAL_THRESHOLDS.items())
        if domain != "未知"
    ]
    return "\n".join(lines)


def parse_chinese_domain(row: dict) -> str:
    domain = row.get("domain") or row.get("primary_category")
    if domain and str(domain).strip():
        return str(domain).strip()
    return "未知"


def normalize_chinese_row(row: dict) -> dict:
    item = dict(row)
    if not item.get("problem"):
        item["problem"] = item.get("question", "")
    if not item.get("answer"):
        item["answer"] = item.get("target", "")
    item["domain"] = parse_chinese_domain(item)
    return item


def load_chinese_dataset(dataset_path: str) -> list[dict]:
    df = pd.read_csv(dataset_path)
    return [normalize_chinese_row(row.to_dict()) for _, row in df.iterrows()]


def load_examples_by_domain(
    dataset_path: str,
    *,
    min_samples: int = 1,
    fixed_examples: list[dict] | None = None,
) -> dict[str, list[dict]]:
    if fixed_examples is not None:
        examples = [normalize_chinese_row(x) for x in fixed_examples]
    else:
        examples = load_chinese_dataset(dataset_path)

    grouped: dict[str, list[dict]] = defaultdict(list)
    for item in examples:
        grouped[item["domain"]].append(item)

    return {
        domain: items
        for domain, items in sorted(grouped.items())
        if len(items) >= min_samples and domain != "未知"
    }
