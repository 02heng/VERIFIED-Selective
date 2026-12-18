"""Persist reproducible experiment configuration alongside CSV outputs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class ExperimentConfig:
    model: str
    temperature: float
    top_p: float
    max_tokens: int
    grader_temperature: float
    dataset: str
    num_examples: int
    seed: int
    runs: int
    conditions: list[str]
    num_threads: int
    api_base_url: str
    retrieval_enabled: bool = False
    retrieval_note: str = (
        "No external retriever is connected. RAG refers to RAG-style prompting instructions only."
    )
    statistical_test: str = "paired t-test on F1 across repeated runs (two-sided)"
    sampling_note: str = "Fixed question subset sampled once with random.Random(seed); reused across runs."

    def save(self, output_dir: str | Path) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        payload["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        path = output_dir / f"experiment_config_seed{self.seed}.json"
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path
