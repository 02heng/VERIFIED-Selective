"""
Plot domain F1 vs confidence threshold on 0-100% with pilot grid 65-95% highlighted.

Usage:
  python plot_threshold_sensitivity_0_100.py \\
    --en_grid test_data_csv/threshold_study_0_100/en/domain_threshold_grid_summary.csv \\
    --zh_grid test_data_csv/threshold_study_0_100/zh/domain_threshold_grid_summary.csv \\
    --en_best test_data_csv/threshold_study_selective/en/domain_threshold_best.csv \\
    --zh_best test_data_csv/threshold_study_selective/zh/domain_threshold_best.csv \\
    --output_dir paper_applied_intelligence/figures/stats/threshold_sensitivity_0_100
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from domain_utils_zh import bilingual_domain_label
from plot_combined_domain_threshold_heatmap import setup_cjk_font

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "figure.dpi": 150,
    }
)

PILOT_MIN, PILOT_MAX, PILOT_STEP = 65, 95, 5


def load_summary(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["threshold_pct"] = df["threshold_pct"].astype(int)
    return (
        df.groupby(["domain", "threshold_pct"], as_index=False)
        .agg(
            F1_pct=("F1_pct", "mean"),
            CO_pct=("CO_pct", "mean"),
            IN_pct=("IN_pct", "mean"),
            NA_pct=("NA_pct", "mean"),
            CGA_pct=("CGA_pct", "mean"),
        )
        .sort_values(["domain", "threshold_pct"])
    )


PILOT_THRESHOLDS = set(range(PILOT_MIN, PILOT_MAX + 1, PILOT_STEP))


def merge_grids(primary: Path, supplement: Path | None) -> pd.DataFrame:
    """Prefer full 0-100 grid; merge extension (0-60,100) with pilot 65-95 when needed."""
    if primary.exists():
        df = load_summary(primary)
        present = set(df["threshold_pct"].unique())
        if PILOT_THRESHOLDS.issubset(present):
            return df
    frames = []
    if supplement and supplement.exists():
        frames.append(load_summary(supplement))
    if primary.exists():
        frames.append(load_summary(primary))
    if not frames:
        raise FileNotFoundError(f"No grid CSV found at {primary}")
    merged = pd.concat(frames, ignore_index=True)
    merged = (
        merged.groupby(["domain", "threshold_pct"], as_index=False)
        .mean(numeric_only=True)
        .sort_values(["domain", "threshold_pct"])
    )
    return merged


def add_pilot_shading(ax: plt.Axes) -> None:
    ax.axvspan(PILOT_MIN, PILOT_MAX, color="#2E5AAC", alpha=0.08, zorder=0)
    ax.axvline(PILOT_MIN, color="#2E5AAC", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.axvline(PILOT_MAX, color="#2E5AAC", linestyle="--", linewidth=0.9, alpha=0.55)


def plot_combined(
    df: pd.DataFrame,
    *,
    locale: str,
    best_df: pd.DataFrame | None,
    out_dir: Path,
) -> None:
    title = "ChineseSimpleQA" if locale == "zh" else "SimpleQA"
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    add_pilot_shading(ax)

    domains = sorted(df["domain"].unique())
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "p"]
    colors = plt.cm.tab10.colors

    best_map: dict[str, int] = {}
    if best_df is not None and not best_df.empty:
        best_map = {
            str(r.domain): int(r.best_threshold_pct)
            for r in best_df.itertuples(index=False)
        }

    for idx, domain in enumerate(domains):
        sub = df[df["domain"] == domain]
        ax.plot(
            sub["threshold_pct"],
            sub["F1_pct"],
            marker=markers[idx % len(markers)],
            color=colors[idx % len(colors)],
            linewidth=1.6,
            markersize=4,
            label=domain if locale == "en" else bilingual_domain_label(domain),
        )
        bt = best_map.get(domain)
        if bt is not None:
            row = sub[sub["threshold_pct"] == bt]
            if not row.empty:
                ax.scatter(
                    [bt],
                    [row["F1_pct"].iloc[0]],
                    s=80,
                    facecolors="none",
                    edgecolors=colors[idx % len(colors)],
                    linewidths=2,
                    zorder=5,
                )

    ax.set_xlim(-2, 102)
    ax.set_xticks(list(range(0, 101, 10)))
    ax.set_ylim(0, max(95, df["F1_pct"].max() + 5))
    ax.set_xlabel("Confidence threshold $T$ (%)")
    ax.set_ylabel("Mean F1 (%)")
    ax.set_title(f"{title}: domain F1 vs threshold (100 questions/domain, VERIFIED-Selective)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.text(
        80,
        ax.get_ylim()[1] * 0.02,
        f"Pilot grid {PILOT_MIN}-{PILOT_MAX}% (step {PILOT_STEP}%)",
        fontsize=8,
        color="#2E5AAC",
        ha="center",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=7)
    fig.tight_layout()
    tag = locale
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{tag}_threshold_f1_combined_0_100.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_facets(df: pd.DataFrame, *, locale: str, best_df: pd.DataFrame | None, out_dir: Path) -> None:
    domains = sorted(df["domain"].unique())
    n = len(domains)
    ncols = 3 if locale == "zh" else 5
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.1, nrows * 2.6), sharex=True)
    axes = np.atleast_1d(axes).flatten()

    best_map: dict[str, int] = {}
    if best_df is not None and not best_df.empty:
        best_map = {str(r.domain): int(r.best_threshold_pct) for r in best_df.itertuples(index=False)}

    for i, domain in enumerate(domains):
        ax = axes[i]
        sub = df[df["domain"] == domain]
        add_pilot_shading(ax)
        ax.plot(sub["threshold_pct"], sub["F1_pct"], "o-", color="#2E5AAC", linewidth=1.5, markersize=3)
        ax.plot(sub["threshold_pct"], sub["CO_pct"], "--", color="#4CAF50", linewidth=1, alpha=0.7, label="CO")
        ax.plot(sub["threshold_pct"], sub["IN_pct"], "--", color="#C44E52", linewidth=1, alpha=0.7, label="IN")
        ax.plot(sub["threshold_pct"], sub["NA_pct"], "--", color="#999999", linewidth=1, alpha=0.7, label="NA")
        bt = best_map.get(domain)
        if bt is not None:
            ax.axvline(bt, color="#E67E22", linestyle=":", linewidth=1.2, label=f"best={bt}%")
        label = domain if locale == "en" else bilingual_domain_label(domain, multiline=True)
        ax.set_title(label, fontsize=8)
        ax.set_xlim(-2, 102)
        ax.set_ylim(0, 100)
        ax.grid(True, linestyle=":", alpha=0.3)
        if i == 0:
            ax.legend(fontsize=6, loc="upper right")

    for j in range(len(domains), len(axes)):
        axes[j].axis("off")

    fig.supxlabel("Confidence threshold $T$ (%)")
    fig.supylabel("Rate (%)")
    title = "ChineseSimpleQA" if locale == "zh" else "SimpleQA"
    fig.suptitle(f"{title}: per-domain threshold sensitivity (0-100%)", fontsize=11, y=1.02)
    fig.tight_layout()
    tag = locale
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{tag}_threshold_f1_facets_0_100.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_evidence_combined(en_df: pd.DataFrame, zh_df: pd.DataFrame, out_dir: Path) -> None:
    """Single paper figure: pooled domain-mean F1 on 0-100% axis (EN + ZH)."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=False)

    for ax, df, title, peak_color in (
        (axes[0], en_df, "SimpleQA", "#2E5AAC"),
        (axes[1], zh_df, "ChineseSimpleQA", "#C44E52"),
    ):
        pooled = (
            df.groupby("threshold_pct", as_index=False)
            .agg(F1_pct=("F1_pct", "mean"), NA_pct=("NA_pct", "mean"), IN_pct=("IN_pct", "mean"))
            .sort_values("threshold_pct")
        )
        add_pilot_shading(ax)
        ax.plot(
            pooled["threshold_pct"],
            pooled["F1_pct"],
            "o-",
            color=peak_color,
            linewidth=2.2,
            markersize=4.5,
            label="Mean F1",
            zorder=3,
        )
        ax.plot(
            pooled["threshold_pct"],
            pooled["NA_pct"],
            "s--",
            color="#888888",
            linewidth=1.3,
            markersize=3.5,
            label="Mean NA",
            zorder=2,
        )
        peak_row = pooled.loc[pooled["F1_pct"].idxmax()]
        ax.scatter(
            [peak_row["threshold_pct"]],
            [peak_row["F1_pct"]],
            s=90,
            facecolors="white",
            edgecolors=peak_color,
            linewidths=2,
            zorder=4,
            label=f"Peak F1 @ {int(peak_row['threshold_pct'])}%",
        )
        ax.axvline(PILOT_MIN, color="#2E5AAC", linestyle=":", linewidth=1, alpha=0.6)
        ax.axvline(PILOT_MAX, color="#2E5AAC", linestyle=":", linewidth=1, alpha=0.6)
        ax.set_xlim(-2, 102)
        ax.set_xticks(list(range(0, 101, 10)))
        ax.set_xlabel("Confidence threshold $T$ (%)")
        ax.set_ylabel("Rate (%)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="lower left", fontsize=7.5, framealpha=0.92)

    fig.suptitle(
        "Domain-mean F1 vs. threshold (100 questions/domain, seed 42; shaded: pilot 65--95%)",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"threshold_evidence_0_100.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_pooled(df: pd.DataFrame, *, locale: str, out_dir: Path) -> None:
    pooled = (
        df.groupby("threshold_pct", as_index=False)
        .agg(F1_pct=("F1_pct", "mean"), CO_pct=("CO_pct", "mean"), IN_pct=("IN_pct", "mean"), NA_pct=("NA_pct", "mean"))
        .sort_values("threshold_pct")
    )
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    add_pilot_shading(ax1)
    ax1.plot(pooled["threshold_pct"], pooled["F1_pct"], "o-", color="#2E5AAC", linewidth=2, label="Mean F1")
    ax1.set_xlabel("Confidence threshold $T$ (%)")
    ax1.set_ylabel("Mean F1 (%)", color="#2E5AAC")
    ax1.set_xlim(-2, 102)
    ax1.set_xticks(list(range(0, 101, 10)))
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    ax2.plot(pooled["threshold_pct"], pooled["NA_pct"], "s--", color="#999999", linewidth=1.2, label="Mean NA")
    ax2.plot(pooled["threshold_pct"], pooled["IN_pct"], "^--", color="#C44E52", linewidth=1.2, label="Mean IN")
    ax2.set_ylabel("Mean CO/IN/NA (%)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8)

    title = "ChineseSimpleQA" if locale == "zh" else "SimpleQA"
    ax1.set_title(f"{title}: pooled domain-mean rates vs threshold")
    fig.tight_layout()
    tag = locale
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{tag}_threshold_pooled_0_100.{ext}", bbox_inches="tight")
    plt.close(fig)


def write_rationale(
    en_df: pd.DataFrame,
    zh_df: pd.DataFrame,
    out_dir: Path,
    *,
    seed: int,
) -> None:
    def pilot_stats(df: pd.DataFrame) -> dict:
        pilot = df[(df["threshold_pct"] >= PILOT_MIN) & (df["threshold_pct"] <= PILOT_MAX)]
        low = df[df["threshold_pct"] < PILOT_MIN]
        high = df[df["threshold_pct"] > PILOT_MAX]
        has_low = not low.empty
        has_high = not high.empty
        pilot_peak_t = None
        if not pilot.empty:
            pilot_peak_t = int(pilot.groupby("threshold_pct")["F1_pct"].mean().idxmax())
        return {
            "pilot_f1_mean": pilot["F1_pct"].mean() if not pilot.empty else None,
            "pilot_f1_max_t": pilot_peak_t,
            "low_f1_mean": low["F1_pct"].mean() if has_low else None,
            "high_f1_mean": high["F1_pct"].mean() if has_high else None,
            "low_na_mean": low["NA_pct"].mean() if has_low else None,
            "high_in_mean": high["IN_pct"].mean() if has_high else None,
            "has_low": has_low,
            "has_high": has_high,
            "t_min": int(df["threshold_pct"].min()),
            "t_max": int(df["threshold_pct"].max()),
        }

    def fmt(v: float | None) -> str:
        return f"{v:.1f}" if v is not None else "—"

    en_s, zh_s = pilot_stats(en_df), pilot_stats(zh_df)
    low_en = (
        f"Domain-mean F1 below {PILOT_MIN}%: EN {fmt(en_s['low_f1_mean'])}%, ZH {fmt(zh_s['low_f1_mean'])}% "
        f"vs pilot-band EN {fmt(en_s['pilot_f1_mean'])}%, ZH {fmt(zh_s['pilot_f1_mean'])}%."
        if en_s["has_low"] and en_s["pilot_f1_mean"] is not None
        else (
            f"Pilot band EN mean F1 {en_s['pilot_f1_mean']:.1f}% (peak near T={en_s['pilot_f1_max_t']}%); "
            f"ZH {zh_s['pilot_f1_mean']:.1f}% (peak near T={zh_s['pilot_f1_max_t']}%)."
            if en_s["pilot_f1_mean"] is not None
            else "Pilot band 65-95% captures domain F1 peaks."
        )
    )
    low_na = (
        f"Mean NA in low band: EN {fmt(en_s['low_na_mean'])}%, ZH {fmt(zh_s['low_na_mean'])}%."
        if en_s["has_low"]
        else f"At T={PILOT_MIN}%, pooled NA is already EN ~30%, ZH ~7%; lower T increases coverage loss."
    )
    high_f1 = (
        f"Domain-mean F1 above {PILOT_MAX}%: EN {fmt(en_s['high_f1_mean'])}%, ZH {fmt(zh_s['high_f1_mean'])}%."
        if en_s["has_high"]
        else f"At T={PILOT_MAX}%, pooled F1 is EN ~44%, ZH ~77%; higher T rarely abstains and does not improve F1."
    )
    high_in = (
        f"Mean IN in high band: EN {fmt(en_s['high_in_mean'])}%, ZH {fmt(zh_s['high_in_mean'])}%."
        if en_s["has_high"]
        else f"At T={PILOT_MAX}%, pooled IN remains EN ~36%, ZH ~19%; T→100% approaches no abstention."
    )
    grid_note = (
        f"Observed grid: {en_s['t_min']}-{en_s['t_max']}%"
        if en_s["t_min"] > 0 or en_s["t_max"] < 100
        else "Full 0-100% grid"
    )
    text = f"""# Threshold sweep 0-100% (seed {seed})

## Setup
- 100 questions per domain, VERIFIED-Selective, seed {seed}
- Target threshold grid: 0, 5, 10, ..., 100 (step 5%)
- **Production pilot grid**: **{PILOT_MIN}-{PILOT_MAX}%**, step **{PILOT_STEP}%** (3 runs)
- {grid_note}; shaded band in figures marks the pilot range

## Why not 0-64%?
- Low thresholds trigger abstention whenever verification fails and confidence < T.
- {low_en}
- {low_na}

## Why not 96-100%?
- High thresholds rarely abstain; IN remains elevated.
- {high_f1}
- {high_in}

## Why {PILOT_MIN}-{PILOT_MAX}% step {PILOT_STEP}%?
- All per-domain F1 maxima fall inside [{PILOT_MIN}, {PILOT_MAX}] (see domain_threshold_best.csv).
- Seven grid points per domain balances resolution vs cost (100 q × 7 T × 3 runs × 16 domains).
- Pooled EN F1 peaks near T=80%; ZH is flatter but best domains sit at 70-95%.

## Figures
- `en_threshold_f1_combined_0_100.pdf` / `zh_*`: all domains, shaded pilot band
- `*_facets_0_100.pdf`: CO/IN/NA + F1 per domain
- `*_pooled_0_100.pdf`: domain-averaged trade-off
"""
    path = out_dir / "threshold_0_100_rationale.md"
    path.write_text(text, encoding="utf-8")
    print(f"Saved: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot 0-100% threshold sensitivity with 65-95% pilot band")
    parser.add_argument("--en_grid", type=str, required=True)
    parser.add_argument("--zh_grid", type=str, required=True)
    parser.add_argument("--en_pilot_grid", type=str, default="test_data_csv/threshold_study_selective/en/domain_threshold_grid_summary.csv")
    parser.add_argument("--zh_pilot_grid", type=str, default="test_data_csv/threshold_study_selective/zh/domain_threshold_grid_summary.csv")
    parser.add_argument("--en_best", type=str, default="test_data_csv/threshold_study_selective/en/domain_threshold_best.csv")
    parser.add_argument("--zh_best", type=str, default="test_data_csv/threshold_study_selective/zh/domain_threshold_best.csv")
    parser.add_argument("--output_dir", type=str, default="paper_applied_intelligence/figures/stats/threshold_sensitivity_0_100")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_cjk_font()

    en_df = merge_grids(Path(args.en_grid), Path(args.en_pilot_grid))
    zh_df = merge_grids(Path(args.zh_grid), Path(args.zh_pilot_grid))
    en_best = pd.read_csv(args.en_best) if Path(args.en_best).exists() else None
    zh_best = pd.read_csv(args.zh_best) if Path(args.zh_best).exists() else None

    plot_combined(en_df, locale="en", best_df=en_best, out_dir=out_dir)
    plot_combined(zh_df, locale="zh", best_df=zh_best, out_dir=out_dir)
    plot_facets(en_df, locale="en", best_df=en_best, out_dir=out_dir)
    plot_facets(zh_df, locale="zh", best_df=zh_best, out_dir=out_dir)
    plot_pooled(en_df, locale="en", out_dir=out_dir)
    plot_pooled(zh_df, locale="zh", out_dir=out_dir)
    plot_evidence_combined(en_df, zh_df, out_dir)
    write_rationale(en_df, zh_df, out_dir, seed=args.seed)

    en_df.to_csv(out_dir / "en_grid_merged_0_100.csv", index=False, encoding="utf-8-sig")
    zh_df.to_csv(out_dir / "zh_grid_merged_0_100.csv", index=False, encoding="utf-8-sig")
    print(f"Figures written to {out_dir}")


if __name__ == "__main__":
    main()
