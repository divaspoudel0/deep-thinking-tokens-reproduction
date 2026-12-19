# Think Deep, Not Just Long — reproduction

Claim-by-claim reproduction of **“Think Deep, Not Just Long: Measuring LLM
Reasoning Effort via Deep-Thinking Tokens”** (arXiv:2602.13517).

The paper defines the deep-thinking ratio (DTR): project each intermediate
layer hidden state into vocabulary space with the unembedding matrix, compute
the Jensen–Shannon divergence (JSD) to the final-layer distribution per token,
take the settling depth as the first layer whose cumulative-minimum JSD falls
below a threshold γ, and count tokens that settle at or beyond a depth
fraction ρ. It then reports that DTR correlates with accuracy more robustly
than token-length and confidence baselines, and that selecting samples by
prefix DTR (Think@n) matches or beats self-consistency at about half the cost.

## What this repository tests

| Paper claim | Where it is tested |
|---|---|
| DTR correlates positively with accuracy, outperforming token count, log-probability, negative perplexity, negative entropy, and self-certainty (Table 1, Fig. 1) | `scoring.benchmark_correlations` over 5-quantile-bin Pearson correlations, plus sample-level point-biserial correlations |
| Results are robust to the settling threshold γ and depth fraction ρ, with γ = 0.5, ρ = 0.85 a good operating point (Sec. 3.2, Fig. 4) | 3×4 γ×ρ sweep recomputed from the same per-token distance trajectories |
| Think@n matches or exceeds Cons@n at roughly 50% cost (Table 2, Fig. 5, Table 3) | Best-of-n aggregation over the same sample pool, ranking by DTR estimated from a 50-token prefix, with the paper cost formulas and corrected cost variants |
| JSD is more consistent than KL divergence and cosine distance (Appendix A) | All three distance metrics recorded per token per layer |
| Think@n improves with more samples and peaks near η = 50% (Appendix C) | Subsampled-n and η sweeps over the recorded pool |

## Scale substitutions (declared)

The paper evaluates 20B–120B models on AIME 2024/2025, HMMT 2025, and
GPQA-Diamond with 25 samples per question (48 for Think@n). This reproduction
uses:

- **Model:** `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` (28 layers), sampled at
  the paper’s DeepSeek-R1 settings (temperature 0.6, top-p 0.95).
- **Benchmarks:** AIME 2024 (30 problems, `HuggingFaceH4/aime_2024`) and
  AIME 2025 (30 problems, `MathArena/aime_2025`). HMMT 2025 and GPQA-Diamond
  are not covered.
- **Samples:** 8 per problem (paper: 25 / 48), maximum 4096 new tokens.
  A 1536 cap was tried first and truncated every trace (R1-distill traces
  on even the easiest AIME problem run roughly 3000 tokens), so the cap
  was raised before any usable run; the truncated fraction is still
  reported per benchmark.
- **Logit lens:** the paper’s Eq. (1) applies the unembedding directly
  (`jsd_raw`). Because released checkpoints normally apply the final RMSNorm
  before the LM head, a final-norm variant (`jsd_norm`) is recorded alongside;
  both are reported throughout. On the R1-distill baseline the raw
  projection saturates (mean DTR ≈ 0.999); JSD uses natural logarithms
  here, so the paper’s γ = 0.75 setting is degenerate (see REPORT.md).
- **Compute:** all generation and metric computation ran on a remote MoLab
  notebook kernel (NVIDIA RTX PRO 6000 Blackwell, 96 GB). Nothing was compiled
  or executed on the author’s laptop beyond editing and version control.

## Repository layout

- `deep_thinking_reproduction/config.py` — experiment configuration
- `deep_thinking_reproduction/problems.py` — benchmark loading
- `deep_thinking_reproduction/prompts.py` — paper Appendix D math prompt
- `deep_thinking_reproduction/answers.py` — `\boxed{}` extraction and scoring
- `deep_thinking_reproduction/generation.py` — batched sampling generation
- `deep_thinking_reproduction/metrics.py` — logit-lens distances, settling
  depths, and DTR grids (JSD/KL/cosine × raw/norm projections)
- `deep_thinking_reproduction/scoring.py` — binned correlations and Think@n
- `deep_thinking_reproduction/pipeline.py` — end-to-end run with per-sample
  JSONL checkpointing to `results/`
- `configs/baseline.json` — the baseline reproduction configuration
- `configs/smoke.json` — a 2-problem smoke configuration

## Running

```bash
python -m deep_thinking_reproduction --config configs/baseline.json --output-dir results
```

Outputs: `results/samples.jsonl` (one record per generated sample, including
the full DTR γ×ρ grid per distance variant), `results/summary.json`
(correlations, sweeps, Think@n accuracies and costs), and
`results/heatmaps.json` (per-layer JSD trajectories for one correct sample
per benchmark, the analogue of the paper’s Figure 2).

## Results

All runs executed on MoLab (RTX PRO 6000 Blackwell, 96 GB). Full tables,
figures, and claim-by-claim assessments are in [REPORT.md](REPORT.md);
machine-readable numbers are in `results/baseline/summary.json`,
`results/qwen/summary.json`, and `results/scale16/summary.json`.

**Baseline** (R1-Distill-Qwen-7B, AIME 2024+2025, 480 samples, cap 4096;
83–85% of traces truncated at the cap, sample accuracy 21.7% / 19.2%):

- Think@n (prefix-50 DTR ranking, η = 50%) ties Cons@n overall
  (31.7% vs 31.7%) at 49% of the token cost — the paper’s Table 2 pattern.
- Final-norm DTR correlates positively with correctness pointwise on
  both benchmarks (r = 0.31 / 0.10) but is not the strongest scorer
  (self-certainty reaches 0.44 pointwise on AIME 2025); raw Eq. (1) DTR
  saturates at ≈ 0.999 and token-length correlations (≈ −1 binned) are
  truncation artifacts. Claim 1 is therefore only partially reproduced.
- γ = 0.75 is degenerate under natural-log JSD (DTR ≡ 0), implying the
  paper’s sweep uses log-base-2 JSD, which the paper does not state.

**Cross-model child** (Qwen3-4B-Thinking-2507, first 10 problems per
benchmark, 160 samples, cap 8192; branch
`orx/qwen3-4b-thinking-model-swap`): all aggregation methods tie Cons@n
per benchmark with Think@n at 50% cost; final-norm DTR is strongest on
the AIME 2024 subset (pointwise r = 0.37) and negative on the AIME 2025
subset (−0.14). Raw DTR does not saturate on Qwen3 (mean 0.75).

**Scale child** (16 samples per problem, branch
`orx/scale-to-16-samples-per-problem`, completed in a second MoLab
sandbox after the first terminated with HTTP 410, resuming from the
baseline checkpoint): correlations are essentially unchanged from
n = 8 (final-norm DTR binned r = 0.83 / 0.39, pointwise 0.32 / 0.08),
but Think@n does not widen its advantage — Cons@n improves to 35.0%
overall while Think@n-raw stays at 31.7%, reopening a −3.3-point gap
at 49.4% of Cons@n cost. Machine-readable numbers:
`results/scale16/summary.json`.
