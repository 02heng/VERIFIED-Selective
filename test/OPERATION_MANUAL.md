# SimpleQA Evaluation Operation Manual

## 1. Overview

This project evaluates QA model responses against dataset answers using an LLM-based grader.
It includes:

- `run_test.py`: run evaluation with DeepSeek API.
- `run_test1.py`: run evaluation with OpenRouter (Claude model).
- `test.py`: main `SimpleQAEval` evaluation logic and grading workflow.
- `common.py`: shared utilities for progress mapping, metrics aggregation, and HTML rendering templates.
- `index.py`: a separate hallucination testing workflow (optional, not required for SimpleQA runs).

Default dataset in `test.py`:

- `simple_QA.csv`

## 2. Prerequisites

- Python 3.10+ (3.11 recommended)
- A valid API key:
  - DeepSeek key for `run_test.py`
  - OpenRouter key for `run_test1.py`

## 3. Installation

From project root:

```bash
python -m venv .venv
```

Activate venv:

- Windows PowerShell:

```bash
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 4. Dataset Preparation

Place `simple_QA.csv` in the project root.

The evaluator expects columns including:

- `problem` (question)
- `answer` (gold answer)
- Optional: `metadata`

## 5. Run Evaluation

### 5.1 DeepSeek pipeline (recommended)

**Baseline 定量对比（审稿意见 #5）：**

```bash
python run_test.py --api_key YOUR_DEEPSEEK_KEY --condition baselines --num_examples 100 --runs 3 --seed 42
python analyze_results.py --summary test_data_csv/experiment_summary_seed42.csv
```

**消融实验（Routing / RAG-style / Consistency / Threshold）：**

```bash
python run_test.py --api_key YOUR_DEEPSEEK_KEY --condition ablation --num_examples 100 --runs 3 --seed 42
```

### Domain-specific threshold tuning (70–95%, step 5%)

Sweep thresholds **per SimpleQA topic** and pick the best F1 for each domain:

```bash
python run_domain_threshold.py --num_threads 5
python analyze_domain_threshold.py --results test_data_csv/domain_threshold_results_seed42.csv
```

Outputs:
- `domain_threshold_results_seed42.csv` — all domain × threshold runs
- `domain_threshold_best.csv` — recommended threshold per domain
- `domain_threshold_grid_summary.csv` — full grid summary

Optional flags: `--min_samples 5`, `--runs 3`, `--thresholds 70-95:5`

**完整论文实验套件：**

```bash
python run_test.py --api_key YOUR_DEEPSEEK_KEY --condition paper --num_examples 100 --runs 3 --seed 42
```

Paper-style comparison (`No-Prompt` vs `VERIFIED`):

```bash
python run_test.py --api_key YOUR_DEEPSEEK_KEY --condition compare --num_examples 100 --runs 3 --seed 42
```

Single condition:

```bash
python run_test.py --api_key YOUR_DEEPSEEK_KEY --condition verified --num_examples 50
python run_test.py --api_key YOUR_DEEPSEEK_KEY --condition no_prompt --num_examples 50
```

All baselines on the same sample:

```bash
python run_test.py --api_key YOUR_DEEPSEEK_KEY --condition all --num_examples 50 --seed 42
```

Arguments:

- `--api_key` (optional if `DEEPSEEK_API_KEY` is set): DeepSeek API key
- `--condition`: `compare` | `baselines` | `ablation` | `threshold` | `paper` | `all` | single modes (`no_prompt`, `verified`, `cot`, ...)
- `--top_p` (default: 1.0), `--max_tokens` (default: 2048)
- `--dataset` (default: `simple_QA.csv`)
- `--num_examples` (default: 100)
- `--runs` (default: 1): repeat evaluation on the same sampled questions
- `--seed` (default: 42)
- `--model` (default: `deepseek-chat`)
- `--temperature` / `--grader_temperature` (default: 0.0)
- `--num_threads` (default: 5)
- `--output_dir` (default: `test_data_csv`)

### 5.2 OpenRouter/Claude pipeline

```bash
python run_test1.py --api_key YOUR_OPENROUTER_KEY --num_examples 50
```

Arguments:

- `--api_key` (required): OpenRouter API key
- `--num_examples` (optional): number of rows to evaluate (default in script: 10)

## 6. Output Files

After each run, files are saved under `test_data_csv/`:

- `detailed_results_<condition>_runXX_<timestamp>.csv`: per-sample output
- `test_answer__<condition>_runXX_<timestamp>.csv`: compact answer log
- `aggregate_metrics_<condition>_runXX_<timestamp>.csv`: CO/IN/NA/CGA/F1 metrics
- `experiment_summary_seed<seed>.csv`: summary across all conditions and runs

Metrics printed to console:

- `CO%`, `IN%`, `NA%`, `CGA%`, `F1%`
- `experiment_config_seed<seed>.json`: API/model/seed/conditions 可复现配置
- `table_baselines.csv`, `table_ablation.csv`, `table_threshold_sensitivity.csv`: 由 `analyze_results.py` 生成，可直接填入论文 Table 9–11

## 7. About HTML Output

`test.py` renders per-sample HTML snippets in memory using Jinja (`common.HTML_JINJA`), but does **not** save a standalone `.html` file by default.

If you need a full HTML report file, you can call `common.make_report(...)` and write the returned string to disk manually.

## 8. Optional: Hallucination Tester (`index.py`)

`index.py` is an independent workflow that:

- Runs hallucination tests,
- Saves CSV results,
- Generates charts (PNG).

It is separate from `SimpleQAEval` and not required for `run_test.py` / `run_test1.py`.

## 9. Common Issues

- **401/403 API error**: key invalid or unauthorized for the model/provider.
- **CSV column error**: check `problem` and `answer` columns exist.
- **No HTML file found**: expected behavior unless custom report export code is added.
- **Slow run**: reduce `--num_examples` for quick validation.

## 10. Recommended Quick Validation

Run a small sample first:

```bash
python run_test.py --api_key YOUR_DEEPSEEK_KEY --condition compare --num_examples 5 --runs 1 --seed 42
```

Then inspect the generated `test_answer__*.csv` file.
