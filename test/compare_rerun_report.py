#!/usr/bin/env python3
"""Compare staging rerun CSVs against current paper numbers (read-only)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TEST = ROOT / "test"
PAPER = ROOT / "paper_applied_intelligence" / "results"
SEED = 784739


def mean_std(series: pd.Series) -> str:
    if len(series) == 1:
        return f"{series.mean():.2f}"
    return f"{series.mean():.2f} ± {series.std(ddof=1):.2f}"


def summarize(path: Path, mode: str) -> dict | None:
    if not path.exists():
        return None
    sub = pd.read_csv(path)
    sub = sub[sub["prompt_mode"] == mode]
    if sub.empty:
        return None
    return {
        "runs": len(sub),
        "CO_pct": mean_std(sub["CO_pct"]),
        "IN_pct": mean_std(sub["IN_pct"]),
        "NA_pct": mean_std(sub["NA_pct"]),
        "CGA_pct": mean_std(sub["CGA_pct"]),
        "F1_pct": mean_std(sub["F1_pct"]),
    }


def parse_val(s: str) -> float:
    return float(str(s).split()[0])


def row_line(label: str, old: dict | None, new: dict | None) -> str:
    if old is None and new is None:
        return f"{label}: (missing both)"
    if old is None:
        return f"{label}: NEW ONLY F1={new['F1_pct']}"
    if new is None:
        return f"{label}: OLD ONLY F1={old['F1_pct']}"
    d_f1 = parse_val(new["F1_pct"]) - parse_val(old["F1_pct"])
    d_in = parse_val(new["IN_pct"]) - parse_val(old["IN_pct"])
    return (
        f"{label}:\n"
        f"  OLD F1={old['F1_pct']}  IN={old['IN_pct']}  NA={old['NA_pct']}\n"
        f"  NEW F1={new['F1_pct']}  IN={new['IN_pct']}  NA={new['NA_pct']}\n"
        f"  DELTA F1={d_f1:+.2f}pp  IN={d_in:+.2f}pp"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stamp", type=str, default=None, help="rerun_YYYYMMDD folder stamp")
    args = parser.parse_args()

    stamp = args.stamp
    if stamp is None:
        candidates = sorted((TEST / "test_data_csv").glob("rerun_*"))
        if not candidates:
            raise SystemExit("No rerun_* folder found under test_data_csv/")
        stamp = candidates[-1].name.replace("rerun_", "")

    en_new = TEST / f"test_data_csv/rerun_{stamp}/experiment_summary_cot_vs_selective_seed{SEED}.csv"
    zh_new = TEST / f"test_data_csv/chinese/rerun_{stamp}/experiment_summary_cot_vs_selective_seed{SEED}.csv"
    en_ab_new = TEST / f"test_data_csv/rerun_{stamp}/experiment_summary_selective_ablation_seed{SEED}.csv"
    zh_ab_new = TEST / f"test_data_csv/chinese/rerun_{stamp}/experiment_summary_selective_ablation_seed{SEED}.csv"

    en_old = TEST / f"test_data_csv/experiment_summary_cot_vs_selective_seed{SEED}.csv"
    zh_old = TEST / f"test_data_csv/chinese/experiment_summary_cot_vs_selective_seed{SEED}.csv"
    en_ab_old = TEST / f"test_data_csv/experiment_summary_selective_ablation_seed{SEED}.csv"
    zh_ab_old = TEST / f"test_data_csv/chinese/experiment_summary_selective_ablation_seed{SEED}.csv"

    en_base_old = TEST / f"test_data_csv/experiment_summary_baselines_seed{SEED}.csv"
    zh_base_old = TEST / f"test_data_csv/chinese/experiment_summary_baselines_seed{SEED}.csv"

    lines = [
        f"# Rerun vs Paper (seed {SEED}, staging rerun_{stamp})",
        "",
        "## Main comparison (No-Prompt unchanged; Selective rerun)",
    ]
    for lang, base_old, cot_new_path, cot_old_path in [
        ("EN", en_base_old, en_new, en_old),
        ("ZH", zh_base_old, zh_new, zh_old),
    ]:
        np_old = summarize(base_old, "no_prompt")
        sel_old = summarize(cot_old_path, "verified_selective")
        sel_new = summarize(cot_new_path, "verified_selective")
        cot_old = summarize(cot_old_path, "cot")
        cot_new = summarize(cot_new_path, "cot")
        lines.append(f"\n### {lang}")
        if np_old:
            lines.append(f"No-Prompt (unchanged): F1={np_old['F1_pct']}")
        lines.append(row_line("Selective", sel_old, sel_new))
        lines.append(row_line("CoT (sanity)", cot_old, cot_new))

    lines.append("\n## Selective ablation (single-run)")
    for lang, ab_old, ab_new in [
        ("EN", en_ab_old, en_ab_new),
        ("ZH", zh_ab_old, zh_ab_new),
    ]:
        lines.append(f"\n### {lang}")
        for mode in [
            "verified_selective",
            "verified_selective_no_verification",
            "verified_selective_no_domain_threshold",
            "verified_selective_no_threshold",
            "verified_selective_no_cot",
        ]:
            lines.append(row_line(mode, summarize(ab_old, mode), summarize(ab_new, mode)))

    report = TEST / f"test_data_csv/rerun_{stamp}/comparison_report.txt"
    text = "\n".join(lines)
    report.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nSaved: {report}")


if __name__ == "__main__":
    main()
