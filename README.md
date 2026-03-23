# Sink-aware attention decomposition offline pipeline

This repository provides a minimal offline PyTorch pipeline for validating sink-aware attention decomposition on dense exact causal attention for a single model and single GPU.

## What it does

- Loads a small causal LM such as `EleutherAI/pythia-160m`.
- Collects per-layer per-head Q/K/V tensors over a configurable text sample set.
- Computes exact dense causal attention offline and measures whether large column norms are concentrated in a small prefix.
- Compares prefix, random, and oracle sink-set selection.
- Evaluates an `Approx-All` baseline against `Exact-Sink + Approx-Tail` under matched sampling budgets.
- Writes CSV/JSONL metrics, plot PNGs, and a short markdown summary.

## Repository layout

- `sink_attention_analysis/`: reusable library code.
- `scripts/run_stage1.py`: offline column-norm and sink-selection analysis.
- `scripts/run_stage2.py`: approximation-quality analysis.
- `scripts/summarize_results.py`: auto-generates a short result summary.
- `configs/`: example experiment configs.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Stage 1

```bash
HF_HOME=/tmp/.hf_home python -m scripts.run_stage1 --config configs/stage1_pythia160m.yaml
```

The example config writes outputs to `/tmp/outputs/stage1_pythia160m`.

Outputs:

- `stage1_col_l2_sq.csv`
- `stage1_summary.csv`
- `stage1_summary.jsonl`
- `stage1_selection.csv`
- `plots/01_avg_col_l2_sq.png`
- `plots/02_alpha_tail_vs_s.png`
- `plots/03_prefix_mass_vs_s.png`
- `plots/04_selection_comparison.png`

## Stage 2

```bash
HF_HOME=/tmp/.hf_home python -m scripts.run_stage2 --config configs/stage2_pythia160m.yaml
```

The example config writes outputs to `/tmp/outputs/stage2_pythia160m`.

Outputs:

- `stage2_metrics.csv`
- `stage2_metrics.jsonl`
- `stage2_summary.csv`
- `plots/05_rel_frob_vs_m.png`
- `plots/06_rel_frob_vs_s.png`
- `plots/07_denominator_error_vs_s.png`

## Summary generation

```bash
python scripts/summarize_results.py \
  --stage1-dir /tmp/outputs/stage1_pythia160m \
  --stage2-dir /tmp/outputs/stage2_pythia160m
```

This writes `/tmp/outputs/stage2_pythia160m/result_summary.md`.

## Notes

- Attention probabilities are computed with a stable causal softmax: subtract row max, exponentiate in float32, then normalize.
- Model forward uses configurable half or bfloat16, while accumulation for attention diagnostics happens in float32.
- Intermediate tensors can be persisted with `analysis.save_intermediate_tensors=true`.
- The current implementation targets GPT-NeoX style architectures such as Pythia first.
- `Approx-All` and `Exact-Sink + Approx-Tail` are implemented as unbiased column-sampling approximations over the exact attention matrix `P` to support rapid offline comparisons before model patching.
