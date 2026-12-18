#!/usr/bin/env python3
"""Sync paper_applied_intelligence/results CSVs and emit LaTeX table row strings."""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TEST = ROOT / "test"
RESULTS = ROOT / "paper_applied_intelligence" / "results"

BASELINE_MODES = ["no_prompt", "self_consistency", "cove", "rag_style", "verified"]
COT_SELECTIVE_MODES = ["cot", "verified_selective"]
SELECTIVE_ABLATION_MODES = [
    "verified_selective",
    "verified_selective_no_verification",
    "verified_selective_no_domain_threshold",
    "verified_selective_no_threshold",
    "verified_selective_no_cot",
]

THRESHOLD_SOURCES = {
    "en_selective_threshold_best_seed42.csv": TEST / "test_data_csv/threshold_study_selective/en/domain_threshold_best.csv",
    "zh_selective_threshold_best_seed42.csv": TEST / "test_data_csv/threshold_study_selective/zh/domain_threshold_best.csv",
}

SUMMARY_COPIES = {
    "en_baseline_summary_seed784739.csv": None,  # built by merge
    "zh_baseline_summary_seed784739.csv": None,
    "en_selective_summary_seed784739.csv": TEST / "test_data_csv/experiment_summary_cot_vs_selective_seed784739.csv",
    "zh_selective_summary_seed784739.csv": TEST / "test_data_csv/chinese/experiment_summary_cot_vs_selective_seed784739.csv",
    "en_selective_ablation_summary_seed784739.csv": TEST / "test_data_csv/experiment_summary_selective_ablation_seed784739.csv",
    "zh_selective_ablation_summary_seed784739.csv": TEST / "test_data_csv/chinese/experiment_summary_selective_ablation_seed784739.csv",
}


def mean_std(series: pd.Series) -> str:
    if len(series) == 1:
        return f"{series.mean():.2f}"
    return f"{series.mean():.2f} ± {series.std(ddof=1):.2f}"


def merge_baseline_summary(baselines_path: Path, cot_selective_path: Path) -> pd.DataFrame:
    """Merge baseline runs with CoT/Selective from the paired comparison batch."""
    base = pd.read_csv(baselines_path)
    cot_sel = pd.read_csv(cot_selective_path)
    merged = pd.concat(
        [
            base[base["prompt_mode"].isin(BASELINE_MODES)],
            cot_sel[cot_sel["prompt_mode"].isin(COT_SELECTIVE_MODES)],
        ],
        ignore_index=True,
    )
    return merged.sort_values(["prompt_mode", "run_index"]).reset_index(drop=True)


def build_baseline_table(baselines_path: Path, cot_selective_path: Path) -> pd.DataFrame:
    """Extended baseline table: all methods except CoT from baselines file; CoT from cot_vs_selective."""
    base = build_table(baselines_path, BASELINE_MODES, "baseline")
    cot = build_table(cot_selective_path, ["cot"], "baseline")
    sel = build_table(cot_selective_path, ["verified_selective"], "baseline")
    sel = sel.rename(columns={"condition": "condition"})
    sel["condition"] = "verified_selective"
    return pd.concat([base, cot, sel], ignore_index=True)


def build_table(summary_path: Path, modes: list[str], group: str) -> pd.DataFrame:
    df = pd.read_csv(summary_path)
    rows = []
    for mode in modes:
        sub = df[df["prompt_mode"] == mode]
        if sub.empty:
            continue
        rows.append(
            {
                "group": group,
                "condition": mode,
                "runs": len(sub),
                "CO_pct": mean_std(sub["CO_pct"]),
                "IN_pct": mean_std(sub["IN_pct"]),
                "NA_pct": mean_std(sub["NA_pct"]),
                "CGA_pct": mean_std(sub["CGA_pct"]),
                "F1_pct": mean_std(sub["F1_pct"]),
            }
        )
    return pd.DataFrame(rows)


def latex_row(label: str, row: pd.Series, bold: bool = False) -> str:
    name = f"\\textbf{{{label}}}" if bold else label
    co, inn, na, cga, f1 = row["CO_pct"], row["IN_pct"], row["NA_pct"], row["CGA_pct"], row["F1_pct"]
    if "±" in co:
        def fmt(s):
            m, s2 = s.split(" ± ")
            return f"${m} \\pm {s2}$"
        return f"{name} & {fmt(co)} & {fmt(inn)} & {fmt(na)} & {fmt(cga)} & {fmt(f1)} \\\\"
    return f"{name} & {co} & {inn} & {na} & {cga} & {f1} \\\\"


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    # Regenerate canonical tables via analyze_results logic
    import subprocess
    jobs = [
        (TEST / "test_data_csv/experiment_summary_baselines_seed784739.csv", RESULTS),
        (TEST / "test_data_csv/chinese/experiment_summary_baselines_seed784739.csv", RESULTS),
        (TEST / "test_data_csv/experiment_summary_cot_vs_selective_seed784739.csv", RESULTS),
        (TEST / "test_data_csv/chinese/experiment_summary_cot_vs_selective_seed784739.csv", RESULTS),
        (TEST / "test_data_csv/experiment_summary_selective_ablation_seed784739.csv", RESULTS),
        (TEST / "test_data_csv/chinese/experiment_summary_selective_ablation_seed784739.csv", RESULTS),
    ]
    for summary, out in jobs:
        subprocess.run(
            ["python", str(TEST / "analyze_results.py"), "--summary", str(summary), "--output_dir", str(out)],
            check=True,
            cwd=TEST,
        )

    en_baselines = TEST / "test_data_csv/experiment_summary_baselines_seed784739.csv"
    zh_baselines = TEST / "test_data_csv/chinese/experiment_summary_baselines_seed784739.csv"
    en_cot_sel = TEST / "test_data_csv/experiment_summary_cot_vs_selective_seed784739.csv"
    zh_cot_sel = TEST / "test_data_csv/chinese/experiment_summary_cot_vs_selective_seed784739.csv"
    en_ablation = TEST / "test_data_csv/experiment_summary_selective_ablation_seed784739.csv"
    zh_ablation = TEST / "test_data_csv/chinese/experiment_summary_selective_ablation_seed784739.csv"

    # Named exports for paper folder (CoT always from cot_vs_selective batch)
    mapping = {
        "en_table_baselines.csv": build_baseline_table(en_baselines, en_cot_sel),
        "zh_table_baselines.csv": build_baseline_table(zh_baselines, zh_cot_sel),
        "en_table_selective_vs_cot.csv": build_table(en_cot_sel, COT_SELECTIVE_MODES, "selective_vs_cot"),
        "zh_table_selective_vs_cot.csv": build_table(zh_cot_sel, COT_SELECTIVE_MODES, "selective_vs_cot"),
        "en_table_selective_ablation_seed784739.csv": build_table(
            en_ablation, SELECTIVE_ABLATION_MODES, "selective_ablation"
        ),
        "zh_table_selective_ablation_seed784739.csv": build_table(
            zh_ablation, SELECTIVE_ABLATION_MODES, "selective_ablation"
        ),
    }
    for name, df in mapping.items():
        df.to_csv(RESULTS / name, index=False, encoding="utf-8-sig")

    # Merged raw summaries (canonical for extended baseline + main comparison)
    merge_baseline_summary(en_baselines, en_cot_sel).to_csv(
        RESULTS / "en_baseline_summary_seed784739.csv", index=False
    )
    merge_baseline_summary(zh_baselines, zh_cot_sel).to_csv(
        RESULTS / "zh_baseline_summary_seed784739.csv", index=False
    )

    for dst, src in SUMMARY_COPIES.items():
        if src is not None and src.exists():
            shutil.copy2(src, RESULTS / dst)

    for dst, src in THRESHOLD_SOURCES.items():
        if src.exists():
            shutil.copy2(src, RESULTS / dst)

    # Legacy seed-42 full VERIFIED ablation
    seed42 = TEST / "test_data_csv/experiment_summary_seed42.csv"
    if seed42.exists():
        df42 = build_table(
            seed42,
            ["verified", "verified_no_routing", "verified_no_rag", "verified_no_consistency", "verified_no_threshold"],
            "ablation",
        )
        df42.to_csv(RESULTS / "en_table_ablation_seed42.csv", index=False, encoding="utf-8-sig")
        shutil.copy2(seed42, RESULTS / "en_ablation_summary_seed42.csv")

    # Print main comparison for tex update
    en_main = pd.read_csv(RESULTS / "en_table_selective_vs_cot.csv")
    zh_main = pd.read_csv(RESULTS / "zh_table_selective_vs_cot.csv")
    en_base = pd.read_csv(RESULTS / "en_table_baselines.csv")
    zh_base = pd.read_csv(RESULTS / "zh_table_baselines.csv")

    print("=== EN main (no_prompt + selective from cot_vs_selective + baselines merge) ===")
    np_row = en_base[en_base.condition == "no_prompt"].iloc[0]
    sel_row = en_main[en_main.condition == "verified_selective"].iloc[0]
    print("No-Prompt:", dict(np_row))
    print("Selective:", dict(sel_row))

    def delta(a, b):
        return float(a.split()[0]) - float(b.split()[0])

    print(f"IN delta: {delta(np_row.IN_pct, sel_row.IN_pct):.2f} pp")
    print(f"F1 delta: {delta(sel_row.F1_pct, np_row.F1_pct):.2f} pp")

    print("\n=== ZH main ===")
    np_row = zh_base[zh_base.condition == "no_prompt"].iloc[0]
    sel_row = zh_main[zh_main.condition == "verified_selective"].iloc[0]
    print("No-Prompt:", dict(np_row))
    print("Selective:", dict(sel_row))
    print(f"IN delta: {delta(np_row.IN_pct, sel_row.IN_pct):.2f} pp")
    print(f"F1 delta: {delta(sel_row.F1_pct, np_row.F1_pct):.2f} pp")


if __name__ == "__main__":
    main()
