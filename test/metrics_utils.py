"""Aggregate metrics and statistical tests aligned with the paper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy import stats


@dataclass
class PaperMetrics:
    total: int
    co_count: int
    in_count: int
    na_count: int

    @property
    def co_pct(self) -> float:
        return 100.0 * self.co_count / self.total if self.total else 0.0

    @property
    def in_pct(self) -> float:
        return 100.0 * self.in_count / self.total if self.total else 0.0

    @property
    def na_pct(self) -> float:
        return 100.0 * self.na_count / self.total if self.total else 0.0

    @property
    def cga(self) -> float:
        attempted = self.total - self.na_count
        return self.co_count / attempted if attempted else 0.0

    @property
    def cga_pct(self) -> float:
        return 100.0 * self.cga

    @property
    def f1(self) -> float:
        cga = self.cga
        co_rate = self.co_count / self.total if self.total else 0.0
        if cga + co_rate == 0:
            return 0.0
        return 2 * cga * co_rate / (cga + co_rate)

    @property
    def f1_pct(self) -> float:
        return 100.0 * self.f1

    def as_dict(self) -> dict[str, float]:
        return {
            "total": self.total,
            "CO": self.co_count,
            "IN": self.in_count,
            "NA": self.na_count,
            "CO_pct": round(self.co_pct, 4),
            "IN_pct": round(self.in_pct, 4),
            "NA_pct": round(self.na_pct, 4),
            "CGA_pct": round(self.cga_pct, 4),
            "F1_pct": round(self.f1_pct, 4),
            "is_correct": self.co_count / self.total if self.total else 0.0,
            "is_incorrect": self.in_count / self.total if self.total else 0.0,
            "is_not_attempted": self.na_count / self.total if self.total else 0.0,
            "accuracy_given_attempted": self.cga,
            "f1": self.f1,
        }


def compute_paper_metrics(results: Iterable[dict]) -> PaperMetrics:
    co = in_ = na = 0
    total = 0
    for row in results:
        total += 1
        if row["is_correct"]:
            co += 1
        elif row["is_incorrect"]:
            in_ += 1
        else:
            na += 1
    return PaperMetrics(total=total, co_count=co, in_count=in_, na_count=na)


def paired_ttest_pvalue(baseline_values: list[float], treatment_values: list[float]) -> float | None:
    if len(baseline_values) < 2 or len(baseline_values) != len(treatment_values):
        return None
    stat = stats.ttest_rel(treatment_values, baseline_values, alternative="two-sided")
    return float(stat.pvalue)
