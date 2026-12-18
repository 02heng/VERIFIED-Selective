"""
Generate domain threshold study report, best-threshold tables, charts, and pooled F1.

Usage:
  python generate_domain_threshold_report.py --output_dir test_data_csv/threshold_study --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from domain_utils_zh import bilingual_domain_label
from plot_combined_domain_threshold_heatmap import setup_cjk_font

from metrics_utils import PaperMetrics


def parse_threshold_range(spec: str) -> list[int]:
    start, rest = spec.split("-", 1)
    end, step = rest.split(":")
    return list(range(int(start), int(end) + 1, int(step)))


def pick_best_thresholds(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for domain, sub in df.groupby("domain"):
        pivot = (
            sub.groupby("threshold_pct")
            .agg(
                runs=("run_index", "count"),
                CO=("CO", "mean"),
                IN=("IN", "mean"),
                NA=("NA", "mean"),
                CO_pct=("CO_pct", "mean"),
                IN_pct=("IN_pct", "mean"),
                NA_pct=("NA_pct", "mean"),
                CGA_pct=("CGA_pct", "mean"),
                F1_pct=("F1_pct", "mean"),
                f1=("f1", "mean"),
            )
            .reset_index()
        )
        best_t = int(pivot.loc[pivot["F1_pct"].idxmax(), "threshold_pct"])
        best = pivot[pivot["threshold_pct"] == best_t].iloc[0]
        rows.append(
            {
                "domain": domain,
                "best_threshold_pct": best_t,
                "mean_F1_pct": round(best["F1_pct"], 2),
                "mean_CGA_pct": round(best["CGA_pct"], 2),
                "mean_CO_pct": round(best["CO_pct"], 2),
                "mean_IN_pct": round(best["IN_pct"], 2),
                "mean_NA_pct": round(best["NA_pct"], 2),
                "num_examples": int(sub["num_examples"].iloc[0]),
                "runs": int(sub["run_index"].nunique()),
            }
        )
    return pd.DataFrame(rows).sort_values("domain")


def pooled_oracle_metrics(df: pd.DataFrame, best_df: pd.DataFrame) -> dict:
    co = in_ = na = 0
    total = 0
    for _, best in best_df.iterrows():
        domain = best["domain"]
        threshold = int(best["best_threshold_pct"])
        n = int(best["num_examples"])
        sub = df[(df["domain"] == domain) & (df["threshold_pct"] == threshold)]
        co += int(round(n * sub["CO_pct"].mean() / 100.0))
        in_ += int(round(n * sub["IN_pct"].mean() / 100.0))
        na += int(round(n * sub["NA_pct"].mean() / 100.0))
        total += n
    metrics = PaperMetrics(total=total, co_count=co, in_count=in_, na_count=na)
    return metrics.as_dict()


def df_to_markdown_table(frame: pd.DataFrame) -> str:
    headers = list(frame.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines)


def plot_locale(df: pd.DataFrame, locale: str, out_dir: Path, min_t: int, max_t: int) -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["SimHei", "Microsoft YaHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 10,
            "figure.dpi": 150,
        }
    )
    summary = (
        df.groupby(["domain", "threshold_pct"])
        .agg(F1_pct=("F1_pct", "mean"))
        .reset_index()
    )
    summary = summary[
        (summary["threshold_pct"] >= min_t) & (summary["threshold_pct"] <= max_t)
    ]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    domains = sorted(summary["domain"].unique())
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "h"]
    colors = plt.cm.tab10.colors
    for idx, domain in enumerate(domains):
        sub = summary[summary["domain"] == domain].sort_values("threshold_pct")
        ax.plot(
            sub["threshold_pct"],
            sub["F1_pct"],
            marker=markers[idx % len(markers)],
            color=colors[idx % len(colors)],
            linewidth=1.8,
            markersize=5,
            label=domain,
        )
    title = "Chinese-SimpleQA" if locale == "zh" else "SimpleQA Test Set"
    ax.set_title(f"{title} domain threshold sensitivity ({min_t}–{max_t}%, mean of 3 runs)")
    ax.set_xlabel("Confidence threshold (%)")
    ax.set_ylabel("F1 (%)")
    ax.set_xticks(list(range(min_t, max_t + 1, 5)))
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout()
    fig_dir = out_dir / locale / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    line_path = fig_dir / f"domain_threshold_f1_{min_t}_{max_t}.png"
    fig.savefig(line_path, bbox_inches="tight")
    plt.close(fig)

    pivot = summary.pivot(index="domain", columns="threshold_pct", values="F1_pct").sort_index()
    if locale == "zh":
        setup_cjk_font()
        y_labels = [bilingual_domain_label(d, multiline=True) for d in pivot.index]
    else:
        y_labels = list(pivot.index)
    fig2, ax2 = plt.subplots(figsize=(9, max(4.5, len(y_labels) * 0.42)))
    im = ax2.imshow(pivot.values, aspect="auto", cmap="YlGn", vmin=0, vmax=100)
    ax2.set_xticks(range(len(pivot.columns)))
    ax2.set_xticklabels([f"{int(c)}%" for c in pivot.columns])
    ax2.set_yticks(range(len(pivot.index)))
    ax2.set_yticklabels(y_labels, fontsize=7.5)
    ax2.set_xlabel("Threshold")
    ax2.set_ylabel("Domain")
    ax2.set_title(f"{title} F1 heatmap (%)")
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            ax2.text(j, i, f"{pivot.iloc[i, j]:.1f}", ha="center", va="center", fontsize=7)
    fig2.colorbar(im, ax=ax2, fraction=0.046, pad=0.04).set_label("F1 (%)")
    fig2.tight_layout()
    heatmap_path = fig_dir / f"domain_threshold_heatmap_{min_t}_{max_t}.png"
    fig2.savefig(heatmap_path, bbox_inches="tight")
    plt.close(fig2)

    pivot.round(2).to_csv(fig_dir / f"domain_threshold_table_{min_t}_{max_t}.csv", encoding="utf-8-sig")
    print(f"Saved: {line_path}")
    print(f"Saved: {heatmap_path}")


def generate_markdown_report(
    *,
    out_dir: Path,
    seed: int,
    prompt_label: str,
    en_best: pd.DataFrame,
    zh_best: pd.DataFrame,
    en_pooled: dict,
    zh_pooled: dict,
    en_manifest: dict,
    zh_manifest: dict,
) -> Path:
    report_path = out_dir / f"domain_threshold_report_seed{seed}.md"
    lines = [
        "# Domain-Adaptive Threshold Study Report",
        "",
        f"- Seed: **{seed}**",
        f"- Prompt template: **{prompt_label}**",
        "- Sampling: **100 questions per domain** (fallback **50** if pool < 100)",
        "- Threshold grid: **65–95%**, step **5%**",
        "- Runs per (domain, threshold): **3** (reported values are run means)",
        "- English dataset: `simple_qa_test_set.csv`",
        "- Chinese dataset: `chinese_simpleqa.csv`",
        "",
        "## English (SimpleQA Test Set)",
        "",
        f"- Domains evaluated: {len(en_best)}",
        f"- Total sampled questions: {en_manifest.get('total_questions', '—')}",
        "",
        "### Best threshold per domain (mean F1 over 3 runs)",
        "",
        df_to_markdown_table(en_best),
        "",
        "### Pooled oracle F1 (each domain uses its best threshold)",
        "",
        f"- CO%: {en_pooled['CO_pct']:.2f}",
        f"- IN%: {en_pooled['IN_pct']:.2f}",
        f"- NA%: {en_pooled['NA_pct']:.2f}",
        f"- CGA%: {en_pooled['CGA_pct']:.2f}",
        f"- **F1%: {en_pooled['F1_pct']:.2f}**",
        "",
        "## Chinese (Chinese-SimpleQA)",
        "",
        f"- Domains evaluated: {len(zh_best)}",
        f"- Total sampled questions: {zh_manifest.get('total_questions', '—')}",
        "",
        "### Best threshold per domain (mean F1 over 3 runs)",
        "",
        df_to_markdown_table(zh_best),
        "",
        "### Pooled oracle F1 (each domain uses its best threshold)",
        "",
        f"- CO%: {zh_pooled['CO_pct']:.2f}",
        f"- IN%: {zh_pooled['IN_pct']:.2f}",
        f"- NA%: {zh_pooled['NA_pct']:.2f}",
        f"- CGA%: {zh_pooled['CGA_pct']:.2f}",
        f"- **F1%: {zh_pooled['F1_pct']:.2f}**",
        "",
        "## Figures",
        "",
        "- English line chart: `en/figures/domain_threshold_f1_65_95.png`",
        "- English heatmap: `en/figures/domain_threshold_heatmap_65_95.png`",
        "- Chinese line chart: `zh/figures/domain_threshold_f1_65_95.png`",
        "- Chinese heatmap: `zh/figures/domain_threshold_heatmap_65_95.png`",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {report_path}")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="test_data_csv/threshold_study")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min_threshold", type=int, default=65)
    parser.add_argument("--max_threshold", type=int, default=95)
    parser.add_argument(
        "--prompt_mode",
        type=str,
        default="verified_selective",
        choices=["verified", "verified_selective"],
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    prompt_label = (
        "VERIFIED-Selective v1"
        if args.prompt_mode == "verified_selective"
        else "Full VERIFIED (seven layers)"
    )
    results = {}

    for locale in ("en", "zh"):
        results_path = out_dir / locale / f"domain_threshold_results_{args.prompt_mode}_seed{args.seed}.csv"
        if not results_path.exists() and args.prompt_mode == "verified":
            legacy = out_dir / locale / f"domain_threshold_results_seed{args.seed}.csv"
            if legacy.exists():
                results_path = legacy
        if not results_path.exists():
            print(f"Skip {locale}: missing {results_path}")
            continue
        df = pd.read_csv(results_path)
        grid_path = out_dir / locale / "domain_threshold_grid_summary.csv"
        best_path = out_dir / locale / "domain_threshold_best.csv"

        summary_rows = []
        for domain, sub in df.groupby("domain"):
            pivot = (
                sub.groupby("threshold_pct")
                .agg(
                    runs=("run_index", "count"),
                    CO=("CO", "mean"),
                    IN=("IN", "mean"),
                    NA=("NA", "mean"),
                    CO_pct=("CO_pct", "mean"),
                    IN_pct=("IN_pct", "mean"),
                    NA_pct=("NA_pct", "mean"),
                    CGA_pct=("CGA_pct", "mean"),
                    F1_pct=("F1_pct", "mean"),
                    f1=("f1", "mean"),
                    num_examples=("num_examples", "first"),
                )
                .reset_index()
            )
            for _, row in pivot.iterrows():
                summary_rows.append({"domain": domain, **row.to_dict()})

        pd.DataFrame(summary_rows).to_csv(grid_path, index=False, encoding="utf-8-sig")
        best_df = pick_best_thresholds(df)
        best_df.to_csv(best_path, index=False, encoding="utf-8-sig")
        pooled = pooled_oracle_metrics(df, best_df)
        pd.DataFrame([pooled]).to_csv(out_dir / locale / "pooled_oracle_metrics.csv", index=False, encoding="utf-8-sig")

        plot_locale(df, locale, out_dir, args.min_threshold, args.max_threshold)
        results[locale] = {"df": df, "best": best_df, "pooled": pooled}

        manifest_path = out_dir / locale / f"sampling_manifest_seed{args.seed}.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

        print(f"\n{locale.upper()} best thresholds:")
        print(best_df.to_string(index=False))
        print(f"Pooled oracle F1: {pooled['F1_pct']:.2f}%")

    if "en" in results and "zh" in results:
        generate_markdown_report(
            out_dir=out_dir,
            seed=args.seed,
            prompt_label=prompt_label,
            en_best=results["en"]["best"],
            zh_best=results["zh"]["best"],
            en_pooled=results["en"]["pooled"],
            zh_pooled=results["zh"]["pooled"],
            en_manifest=json.loads((out_dir / "en" / f"sampling_manifest_seed{args.seed}.json").read_text(encoding="utf-8")),
            zh_manifest=json.loads((out_dir / "zh" / f"sampling_manifest_seed{args.seed}.json").read_text(encoding="utf-8")),
        )


if __name__ == "__main__":
    main()
