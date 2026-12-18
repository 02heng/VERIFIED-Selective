"""Minimal placeholder architecture diagram for Overleaf until Codex image is added."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(10, 3))
ax.set_xlim(0, 10)
ax.set_ylim(0, 3)
ax.axis("off")

steps = [
    "1. CoT Answer",
    "2. Verify Claims",
    "3. Confidence",
    "4. Domain T",
    "5. Abstain Gate",
]
xs = [0.3, 2.3, 4.3, 6.3, 8.3]
for x, label in zip(xs, steps):
    box = FancyBboxPatch((x, 1), 1.6, 1, boxstyle="round,pad=0.05", fc="#E8EEF7", ec="#2E5AAC")
    ax.add_patch(box)
    ax.text(x + 0.8, 1.5, label, ha="center", va="center", fontsize=9)
for i in range(len(xs) - 1):
    ax.add_patch(FancyArrowPatch((xs[i] + 1.6, 1.5), (xs[i + 1], 1.5), arrowstyle="->", mutation_scale=12, color="#666"))

ax.text(5, 0.3, "VERIFIED-Selective (no external retriever)", ha="center", fontsize=10, color="#333")
out = Path(__file__).resolve().parent.parent / "paper_applied_intelligence" / "figures" / "architecture" / "verified_selective_pipeline"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
print(f"Saved {out}.pdf")
