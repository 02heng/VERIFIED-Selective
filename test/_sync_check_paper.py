"""Compare paper main.tex table values against latest CSV summaries."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper_applied_intelligence" / "main.tex"
RESULTS = ROOT / "paper_applied_intelligence" / "results"


def mean_std(series: pd.Series) -> tuple[float, float, str]:
    if len(series) == 1:
        m = series.mean()
        return m, 0.0, f"{m:.2f}"
    m, s = series.mean(), series.std(ddof=1)
    return m, s, f"{m:.2f} ± {s:.2f}"


def summarize(df: pd.DataFrame, mode: str) -> dict:
    sub = df[df["prompt_mode"] == mode].sort_values("run_index")
    _, _, co = mean_std(sub["CO_pct"])
    _, _, inn = mean_std(sub["IN_pct"])
    _, _, na = mean_std(sub["NA_pct"])
    _, _, cga = mean_std(sub["CGA_pct"])
    m, s, f1 = mean_std(sub["F1_pct"])
    return {"CO_pct": co, "IN_pct": inn, "NA_pct": na, "CGA_pct": cga, "F1_pct": f1, "F1_mean": m, "F1_std": s, "runs": sub}


def parse_tex_table_values(tex: str, label: str) -> dict[str, dict]:
    """Extract first data row values after label block (simplified)."""
    pass


def check_raw_vs_paper_csv():
    pairs = [
        ("EN baselines", "test/test_data_csv/experiment_summary_seed784739.csv", "en_table_baselines.csv", ["no_prompt", "cot", "verified"]),
        ("ZH baselines", "test/test_data_csv/chinese/experiment_summary_seed784739.csv", "zh_table_baselines.csv", ["no_prompt", "cot", "verified"]),
        ("EN selective", "test/test_data_csv/experiment_summary_cot_vs_selective_seed784739.csv", None, ["cot", "verified_selective"]),
        ("ZH selective", "test/test_data_csv/chinese/experiment_summary_cot_vs_selective_seed784739.csv", None, None),
    ]
    issues = []
    for name, raw_rel, paper_csv, modes in pairs:
        raw = pd.read_csv(ROOT / raw_rel)
        if paper_csv:
            paper = pd.read_csv(RESULTS / paper_csv)
            for _, prow in paper.iterrows():
                mode = prow["condition"]
                comp = summarize(raw, mode)
                for col in ["CO_pct", "IN_pct", "NA_pct", "CGA_pct", "F1_pct"]:
                    if str(prow[col]) != comp[col]:
                        issues.append(f"{name} {mode} {col}: paper={prow[col]} raw={comp[col]}")
        else:
            for mode in modes or []:
                if raw[raw.prompt_mode == mode].empty:
                    issues.append(f"{name} missing mode {mode} in raw")
    return issues


def recompute_all_tables():
    """Return dict of expected table rows from canonical raw summaries."""
    tables = {}
    en = pd.read_csv(ROOT / "test/test_data_csv/experiment_summary_seed784739.csv")
    zh = pd.read_csv(ROOT / "test/test_data_csv/chinese/experiment_summary_seed784739.csv")
    en_sel = pd.read_csv(ROOT / "test/test_data_csv/experiment_summary_cot_vs_selective_seed784739.csv")
    zh_sel = pd.read_csv(ROOT / "test/test_data_csv/chinese/experiment_summary_cot_vs_selective_seed784739.csv")
    en_ab = pd.read_csv(ROOT / "test/test_data_csv/experiment_summary_selective_ablation_seed784739.csv")
    zh_ab = pd.read_csv(ROOT / "test/test_data_csv/chinese/experiment_summary_selective_ablation_seed784739.csv")

    for lang, df, key in [("en", en, "baselines"), ("zh", zh, "baselines")]:
        rows = {}
        for mode in df.prompt_mode.unique():
            rows[mode] = summarize(df, mode)
        tables[f"{lang}_{key}"] = rows
    for lang, df in [("en", en_sel), ("zh", zh_sel)]:
        rows = {}
        for mode in df.prompt_mode.unique():
            rows[mode] = summarize(df, mode)
        tables[f"{lang}_main"] = rows
    for lang, df in [("en", en_ab), ("zh", zh_ab)]:
        rows = {}
        for mode in df.prompt_mode.unique():
            rows[mode] = summarize(df, mode)
        tables[f"{lang}_ablation"] = rows
    return tables, en, zh, en_sel


def pvalues(en, zh, en_sel):
    out = {}
    for lang, df, np_m, sel_m in [
        ("en", en, "no_prompt", "verified_selective"),
        ("zh", zh, "no_prompt", "verified_selective"),
    ]:
        a = df[df.prompt_mode == np_m].sort_values("run_index")["F1_pct"].values
        b = df[df.prompt_mode == sel_m].sort_values("run_index")["F1_pct"].values
        out[f"{lang}_sel_vs_np"] = stats.ttest_rel(b, a).pvalue
    for lang, df in [("en", en_sel), ("zh", en_sel)]:
        a = df[df.prompt_mode == "cot"].sort_values("run_index")["F1_pct"].values
        b = df[df.prompt_mode == "verified_selective"].sort_values("run_index")["F1_pct"].values
        out[f"{lang}_sel_vs_cot"] = stats.ttest_rel(b, a).pvalue
    for lang, df in [("en", en), ("zh", zh)]:
        a = df[df.prompt_mode == "no_prompt"].sort_values("run_index")["F1_pct"].values
        b = df[df.prompt_mode == "verified"].sort_values("run_index")["F1_pct"].values
        out[f"{lang}_verified_vs_np"] = stats.ttest_rel(b, a).pvalue
    return out


def fmt_pct(m: float, s: float = 0, one_run: bool = False) -> str:
    if one_run:
        return f"{m:.2f}"
    return f"${m:.2f} \\pm {s:.2f}$"


def main():
    issues = check_raw_vs_paper_csv()
    tables, en, zh, en_sel = recompute_all_tables()
    pvals = pvalues(en, zh, en_sel)

    print("=== P-values (recomputed) ===")
    for k, v in pvals.items():
        print(f"  {k}: p={v:.4f}")

    print("\n=== Main EN no_prompt vs selective ===")
    np_r = tables["en_main"]["no_prompt"]
    sel_r = tables["en_main"]["verified_selective"]
    print(f"  no_prompt F1: {np_r['F1_pct']}")
    print(f"  selective F1: {sel_r['F1_pct']}")
    print(f"  delta IN: {float(sel_r['IN_pct'].split()[0]) - float(np_r['IN_pct'].split()[0]):.2f} pp")

    print("\n=== Issues raw vs paper CSV ===")
    if issues:
        for i in issues:
            print(" ", i)
    else:
        print("  None")

    # Check appendix legacy ablation
    leg = pd.read_csv(RESULTS / "en_table_ablation_seed42.csv")
    raw_leg = pd.read_csv(ROOT / "test/test_data_csv/experiment_summary_seed42.csv") if (ROOT / "test/test_data_csv/experiment_summary_seed42.csv").exists() else None
    print("\n=== Legacy full VERIFIED ablation (seed 42) in paper ===")
    print(leg.to_string(index=False))

    return tables, pvals, issues


if __name__ == "__main__":
    main()
