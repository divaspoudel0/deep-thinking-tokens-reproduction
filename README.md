# Reproduction: “Think Deep, Not Just Long”

**Measuring LLM Reasoning Effort via Deep-Thinking Tokens** · [arXiv:2602.13517](https://arxiv.org/abs/2602.13517) (ICML 2026)

This repository contains an independent, claim-by-claim reproduction of the
paper’s empirical results, executed at reduced scale on remote cloud compute
(MoLab). It includes the measurement implementation, the recorded outputs of
three runs, and a full report with figures.

## Summary

The paper proposes the **deep-thinking ratio (DTR)** — the fraction of
generated tokens whose internal predictions, projected from intermediate
layers, settle only in the deepest layers — as a measure of inference-time
reasoning effort, and **Think@n**, a selection rule that majority-votes over
the highest-DTR samples ranked from a 50-token prefix.

This reproduction evaluates both contributions on AIME 2024 and AIME 2025
with smaller models and fewer samples per problem. The principal findings:

| Claim | Paper | This reproduction |
|---|---|---|
| DTR correlates with accuracy more robustly than length and confidence baselines (Table 1) | Mean r = 0.687, strongest scorer | Partially reproduced: final-norm DTR is positive pointwise on both benchmarks, but confidence baselines match or exceed it on AIME 2025; the raw Eq. (1) projection saturates |
| Robustness to settling threshold γ and depth fraction ρ (Sec. 3.2) | γ matters more than ρ; (0.5, 0.85) recommended | Not reproduced as stated; γ = 0.75 is degenerate under natural-log JSD, indicating the paper’s sweep assumes log₂ JSD (unstated) |
| Think@n matches/exceeds self-consistency at ≈50% cost (Table 2) | Matches/exceeds on all benchmarks | Reproduced in matching form: ties Cons@n overall (31.7% vs 31.7%) at 49% of token cost; at n = 16 the gap reopens (−3.3 pts), so the Appendix C widening advantage is not reproduced |

Absolute accuracies are depressed by trace truncation (76–95% of generations
reach the token cap), which confounds length-based correlations; magnitudes
should therefore be compared qualitatively, not numerically, to the paper.
See [REPORT.md](REPORT.md) for the full evidence, per-claim assessments,
figures, and limitations.

## Reproduction scope

| Dimension | Paper | This study |
|---|---|---|
| Models | GPT-OSS-20B/120B, DeepSeek-R1-70B, Qwen3-30B-Thinking | DeepSeek-R1-Distill-Qwen-7B (baseline, scale); Qwen3-4B-Thinking-2507 (cross-model) |
| Benchmarks | AIME 2024/2025, HMMT 2025, GPQA-Diamond | AIME 2024, AIME 2025 (30 problems each; Qwen3 child: first 10 per benchmark) |
| Samples per problem | 25 (correlations); 48 (Think@n) | 8 (baseline, Qwen3); 16 (scale child) |
| Decoding | Temperature 0.6, top-p 0.95 (R1/Qwen3) | Same; Qwen3 child adds top-k = 20 per its model card |
| Token budget | Traces up to tens of thousands | 4096 (baseline/scale); 8192 (Qwen3) |
| DTR configuration | γ = 0.5, ρ = 0.85, JSD logit lens | Same grid, with raw and final-norm projections and JSD/KL/cosine variants recorded |

Prompts follow the paper’s Appendix D. All experiment code was executed on a
remote MoLab kernel (NVIDIA RTX PRO 6000 Blackwell, 96 GB); only editing,
version control, and file transfer occurred locally.

## Repository structure

```
deep_thinking_reproduction/
  config.py       Experiment configuration (JSON)
  problems.py     Benchmark loading (AIME 2024/2025)
  prompts.py      Appendix D math prompt
  answers.py      \boxed{} extraction and scoring
  generation.py   Batched sampling generation
  metrics.py      Logit-lens distances, settling depths, DTR grids
  scoring.py      Binned correlations and Think@n aggregation/costs
  pipeline.py     End-to-end run with per-sample checkpointing
configs/          baseline.json, smoke.json
results/
  baseline/       R1-Distill-Qwen-7B, 480 samples (summary + records)
  qwen/           Qwen3-4B-Thinking-2507, 160 samples
  scale16/        R1-Distill-Qwen-7B, 960 samples (n = 16)
images/           Figures used in REPORT.md
REPORT.md         Claim-by-claim report
```

Experiment branches: `orx/baseline-dtr-reproduction-r1-distill-qwen-7b-aim`
(baseline), `orx/qwen3-4b-thinking-model-swap`, and
`orx/scale-to-16-samples-per-problem` (children). Each run executed the fixed
command below on the committed branch snapshot.

## Getting started

Requirements: Python ≥ 3.10, PyTorch, Transformers, Datasets, NumPy, and a
CUDA-capable GPU. Models and datasets download automatically from the
Hugging Face Hub on first use.

```bash
pip install -e .
python -m deep_thinking_reproduction \
  --config configs/baseline.json \
  --output-dir results
```

Outputs per run: `samples.jsonl` (one record per generated sample, including
the full DTR grids over distance metrics, thresholds, and depth fractions),
`summary.json` (correlations, hyperparameter sweeps, Think@n accuracies and
costs), and `heatmaps.json` (per-layer JSD trajectories). A two-problem
configuration for smoke-testing the pipeline is provided in
`configs/smoke.json`.

## Citation

```bibtex
@misc{chen2026thinkdeep,
  title         = {Think Deep, Not Just Long: Measuring LLM Reasoning
                   Effort via Deep-Thinking Tokens},
  author        = {Chen, Wei-Lin and Peng, Liqian and Tan, Tian and Zhao, Chao
                   and Chen, Blake JianHang and Lin, Ziqian and Go, Alec
                   and Meng, Yu},
  year          = {2026},
  eprint        = {2602.13517},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}
```

Datasets: AIME 2024 (`HuggingFaceH4/aime_2024`) and AIME 2025
(`MathArena/aime_2025`). Models: `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`
and `Qwen/Qwen3-4B-Thinking-2507`.
