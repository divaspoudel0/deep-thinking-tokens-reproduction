# Think Deep, Not Just Long — claim-by-claim reproduction report

Paper: “Think Deep, Not Just Long: Measuring LLM Reasoning Effort via
Deep-Thinking Tokens”, arXiv:2602.13517v2 (ICML 2026).
Code: https://github.com/divaspoudel0/deep-thinking-tokens-reproduction
(branches `main` = baseline snapshot, `orx/qwen3-4b-thinking-model-swap`,
`orx/scale-to-16-samples-per-problem`).
All generation and metric computation ran on a remote MoLab kernel
(NVIDIA RTX PRO 6000 Blackwell, 96 GB; 20 CPU cores, 160 GB RAM).
Nothing was compiled or executed on the author’s laptop beyond editing,
version control, and file transfer.

## Headline result

The strongest replicated result is the **Think@n cost claim**: ranking
8 samples per problem by 50-token-prefix DTR and majority-voting over the
top half (η = 50%) **matched** standard self-consistency accuracy overall
(31.7% vs 31.7% over AIME 2024+2025; AIME 2024: 40.0% vs 40.0%, AIME 2025:
23.3% vs 23.3%) at **49% of the Cons@n token cost** (16.03k vs 31.62k
generated tokens per problem, paper cost formula; −48.7% under the
corrected prefix accounting). That is the paper’s Table 2 pattern
(“matches or exceeds Cons@n at about half the cost”) at reduced scale.

The correlation claim (Claim 1) reproduced only in direction and only for
the final-norm DTR variant: pointwise DTR correlations are positive on
both benchmarks (r = 0.31 AIME 2024, 0.10 AIME 2025), but binned
correlations are benchmark-dependent (0.85 vs 0.37), confidence baselines
match or exceed DTR on AIME 2025, and the paper-literal Eq. (1) raw
projection is degenerate (mean DTR 0.999, range < 0.01). Absolute
accuracies are far below the paper’s regimes (sample accuracy 21.7% /
19.2%, with 83–85% of traces truncated at the 4096-token cap), so the
correlation magnitudes here are confounded by truncation pile-up at the
cap and should not be read as estimates of the paper’s Table 1 values.

## Scope and substitutions

The paper evaluates GPT-OSS-20B/120B, DeepSeek-R1-70B, and
Qwen3-30B-Thinking on AIME 2024, AIME 2025, HMMT 2025, and GPQA-Diamond,
with 25 samples per question for correlations and n = 48, η = 50% for
Think@n. This reproduction is the smallest honest version that fits the
available remote compute:

| Aspect | Paper | This reproduction |
|---|---|---|
| Model | 20B–120B reasoning models | DeepSeek-R1-Distill-Qwen-7B (28 layers) baseline; Qwen3-4B-Thinking-2507 in the cross-model child |
| Benchmarks | AIME 24/25, HMMT 25, GPQA-Diamond | AIME 2024 + AIME 2025 (30 problems each) |
| Samples per problem | 25 (correlations), 48 (Think@n) | 8 baseline; 16 in the scale child |
| Max new tokens | Traces up to tens of thousands | 4096 (see truncation note below) |
| Decoding | R1/Qwen3: temperature 0.6, top-p 0.95 | Same |
| DTR | γ = 0.5, ρ = 0.85, JSD logit lens | Same, with raw Eq. (1) and final-norm projections both recorded |
| Seed | Averaged over 30 decoding seeds (correlations) | Single fixed sampling seed (17) |

Prompts follow the paper’s Appendix D math prompt: problem statement plus
“Please reason step by step, and put your final answer within
\boxed{}.” Answers are extracted from the last complete `\boxed{}` and
compared numerically to the gold answer.

DTR follows the paper’s Algorithm 1: project intermediate-layer hidden
states with the unembedding matrix per generated token, compute JSD to
the final-layer distribution per layer, take the settling depth as the
first layer whose cumulative-minimum JSD is at most γ, and count tokens
settling at or beyond ⌈ρL⌉. Generation is batched sampling; metrics use
a teacher-forced second pass reproducing the same per-position
distributions. Two projections are recorded per token: `jsd_raw`
(unembedding applied directly to intermediate hidden states, Eq. (1)
literal) and `jsd_norm` (final RMSNorm applied first, standard logit-lens
practice for released checkpoints). KL and cosine variants are recorded
the same way. JSD here uses natural logarithms (maximum ln 2 ≈ 0.693);
the paper does not state the log base, and its γ ∈ {0.25, 0.5, 0.75}
sweep is only meaningful under a log-base-2 JSD bounded by 1 — see
Claim 2.

**Truncation regime (important).** A first baseline attempt at a
1536-token cap truncated every trace (0/96 correct). A probe at 4096
showed even the easiest AIME problem’s traces run roughly 2900–3100
tokens and answer correctly, so the cap was raised to 4096 before the
recorded run. Even then, 82.9% (AIME 2024) and 84.6% (AIME 2025) of
traces hit the cap without emitting EOS, mean length is 3953 tokens on
both benchmarks, and sample accuracy is only 21.7% / 19.2%. Length-based
correlations are therefore inflated by the pile-up of incorrect traces
at exactly 4096 tokens. The Qwen3 child exists partly to check whether
the claims behave differently in a less truncated regime.

## Claim 1 — DTR tracks accuracy better than length and confidence

Paper evidence (Table 1, average over 32 model–benchmark settings):
token count r = −0.594, log-probability 0.527, negative perplexity 0.219,
negative entropy 0.571, self-certainty 0.605, DTR 0.687 (strongest, and
positive in 30 of 32 settings). Figure 1 (GPT-OSS-120B-medium average):
token count −0.544, DTR 0.828.

Observed evidence (baseline, 240 samples per benchmark, single seed).
Binned r is the paper’s 5-bin protocol (equal-count bins, bin-mean score
vs bin accuracy); pointwise r is the sample-level Pearson correlation
with correctness, reported for transparency.

| Scorer | AIME24 binned | AIME24 pointwise | AIME25 binned | AIME25 pointwise | Paper avg |
|---|---|---|---|---|---|
| Token count | −0.99 | −0.66 | −1.00 | −0.74 | −0.594 |
| Log-probability | −0.28 | −0.07 | 0.96 | 0.29 | 0.527 |
| Negative entropy | 0.83 | 0.09 | 0.92 | 0.42 | 0.571 |
| Self-certainty | 0.92 | 0.14 | 0.94 | 0.44 | 0.605 |
| DTR raw Eq.(1) | −0.66 | −0.06 | 0.68 | 0.19 | 0.687 (DTR) |
| DTR final-norm | 0.85 | 0.31 | 0.37 | 0.10 | 0.687 (DTR) |

Assessment: **partially reproduced.** The sign pattern for token length
(strongly negative) and for final-norm DTR (positive on both benchmarks
pointwise; positive binned on both) matches the paper’s direction. But
DTR is not the strongest scorer here: on AIME 2025 the confidence
baselines dominate binned correlations (self-certainty 0.94, negative
entropy 0.92, log-probability 0.96 vs DTR-norm 0.37), and pointwise
self-certainty (0.44) beats DTR-norm (0.10). The near-perfect token-count
correlations (|r| ≈ 1 binned) are a truncation artifact, not evidence
about reasoning length per se. The raw Eq. (1) projection is degenerate:
mean DTR 0.9987 (AIME 2024) / 0.9989 (AIME 2025) with total range below
0.01, so its correlations are artifacts of microscopic variations. If
the paper’s implementation applied the unembedding without the final
norm (Eq. (1) literal), its DTR column could not have behaved as
reported on these model families; the final-norm reading is the one
consistent with the paper’s qualitative results.

![Correlations](images/correlations.svg)

Figure 1. Pearson r between each score and correctness (paper 5-bin
protocol), per benchmark, with paper Table 1 averages as diamonds.
Single sampling seed; 83–85% of traces truncated at 4096 tokens.

## Claim 2 — γ and ρ robustness, (0.5, 0.85) operating point

Paper evidence (Sec. 3.2, Fig. 4, GPQA-D with GPT-OSS-20B-high): γ
matters more than ρ; γ = 0.25 flattens the trend; stricter settings
shrink the DTR range; (γ, ρ) = (0.5, 0.85) is the recommended balance.

Observed evidence (final-norm JSD, binned r; range = max−min sample DTR):

| Setting | AIME24 binned r | AIME24 range | AIME25 binned r | AIME25 range |
|---|---|---|---|---|
| γ=0.25, ρ=0.85 | 0.87 | 0.32 | −0.54 | 0.28 |
| γ=0.5, ρ=0.85 | 0.85 | 0.44 | 0.37 | 0.38 |
| γ=0.75, ρ=0.85 | undefined (DTR≡0) | 0.00 | undefined (DTR≡0) | 0.00 |
| γ=0.5, ρ=0.80 | 0.88 | 0.38 | 0.08 | 0.29 |
| γ=0.5, ρ=0.90 | 0.92 | 0.43 | 0.12 | 0.32 |
| γ=0.5, ρ=0.95 | 0.86 | 0.33 | −0.92 | 0.35 |

Assessment: **not reproduced as stated; one specification gap found.**
γ = 0.75 is degenerate under natural-log JSD because JSD ≤ ln 2 ≈ 0.693
< 0.75, so every token “settles” at layer 1 and DTR ≡ 0. The paper’s
γ sweep therefore implies a log-base-2 (unit-bounded) JSD, which the
paper never states — under that reading our γ = 0.5 setting is stricter
than the paper’s (0.5 nat-log ≈ 0.72 log2). Within our grid, ρ variation
is comparatively benign on AIME 2024 (binned r 0.85–0.92) but unstable
on AIME 2025 (0.08 to −0.92), and γ variation flips sign on AIME 2025,
so “γ matters more than ρ” holds on neither benchmark cleanly here.
The DTR-range mechanism also does not match: raising γ from 0.25 to 0.5
(nat-log) *increases* the observed range on both benchmarks
(0.32→0.44, 0.28→0.38), opposite to the paper’s Fig. 4 description,
before γ = 0.75 collapses it to zero.

![Gamma bins](images/gamma_bins.svg)

Figure 2. Bin accuracy against mean final-norm DTR in 5 bins per γ at
ρ = 0.85. γ = 0.75 is degenerate (all DTR = 0) and omitted.

## Claim 3 — Think@n matches Cons@n at about half the cost

Paper evidence (Table 2): with n = 48, η = 50%, prefix 50, Think@n
matches or exceeds Cons@n accuracy on all four benchmarks for both
OSS-120B-medium and Qwen3-4B-Thinking, at 48–50% of Cons@n token cost
(paper cost formulas). Table 3: prefix 50 matches longer prefixes and
the full sequence on AIME 2025.

Observed evidence (baseline pool, n = 8, η = 50%, prefix 50; accuracy is
majority-vote problem accuracy over 30 problems per benchmark):

| Method | AIME24 acc | AIME24 cost k (Δ vs Cons) | AIME25 acc | AIME25 cost k (Δ) | Overall acc | Overall cost k (Δ) |
|---|---|---|---|---|---|---|
| Cons@n | 40.0% | 31.62 (—) | 23.3% | 31.62 (—) | 31.7% | 31.62 (—) |
| Mean@n | 21.7% | 31.62 (—) | 19.2% | 31.62 (—) | 20.4% | 31.62 (—) |
| Long@n | 33.3% | 31.62 (—) | 23.3% | 31.62 (—) | 28.3% | 31.62 (—) |
| Short@n | 40.0% | 31.34 (−1%) | 23.3% | 31.37 (−1%) | 31.7% | 31.35 (−1%) |
| Self-Certainty@n† | 36.7% | 15.83 (−50%) | 23.3% | 16.11 (−49%) | 30.0% | 15.97 (−49%) |
| Think@n raw† | 40.0% | 15.98 (−49%) | 23.3% | 16.08 (−49%) | 31.7% | 16.03 (−49%) |
| Think@n norm† | 36.7% | — | 23.3% | — | 30.0% | — |

† ranked by the named score estimated from a 50-token prefix.

Assessment: **reproduced in its matching form.** Think@n with raw-prefix
ranking ties Cons@n on both benchmarks overall at 49.3% of the cost
(48.7% under corrected prefix accounting: 16.23k vs 31.62k), and beats
Mean@n and Long@n clearly. It does not *exceed* Cons@n here, and the
final-norm ranking variant is slightly worse on AIME 2024 (36.7% vs
40.0%). The near-tie with a saturated raw-prefix score (prefix raw DTR
is compressed near 1.0) also means part of Think@n-raw’s success may be
arbitrary tie-breaking among near-equal prefixes rather than DTR signal;
the norm variant’s one-benchmark shortfall is the cleaner datapoint.
Short@n matches Cons@n accuracy in this pool but saves almost nothing
because most traces pile up at the 4096 cap (the paper’s Short@n saved
only 7–18% as well).

![Pareto](images/pareto_think_at_n.svg)

Figure 3. Majority-vote accuracy against inference cost per problem
(paper cost formula), averaged over AIME 2024+2025. Think@n (norm) cost
recomputed from the recorded pool with the same formula.

## Appendix A — distance metric choice

Paper evidence: JSD DTR r = 0.869 (AIME 25) and 0.895 (HMMT 25) on
OSS-120B-medium, vs cosine 0.633 / 0.172 and KL −0.698 / 0.409.

Observed evidence (binned r at γ = 0.5, ρ = 0.85; pointwise in
`data/summary.json`):

| Variant | AIME24 binned | AIME24 pointwise | AIME25 binned | AIME25 pointwise |
|---|---|---|---|---|
| JSD final-norm | 0.85 | 0.31 | 0.37 | 0.10 |
| KL final-norm | 0.87 | 0.15 | −0.94 | −0.23 |
| Cosine | −0.95 | −0.48 | −0.98 | −0.57 |
| JSD raw | −0.66 | −0.06 | 0.68 | 0.19 |
| KL raw | −0.27 | −0.03 | 0.20 | 0.10 |

Assessment: **qualitatively reproduced.** Cosine DTR is consistently
(and here strongly negatively) associated with accuracy — the paper
found it weaker/unstable; KL flips sign across benchmarks, matching the
paper’s instability report; JSD-norm is the variant that stays positive
in both pointwise measurements. Raw-projection variants remain
degenerate (means ≈ 0.999).

## Appendix C — n and η for Think@n

Paper evidence: Think@n improves monotonically for n ∈ {16, 32, 48} with
a widening gap over Cons@n; accuracy peaks at η = 50%.

Observed evidence (subsamples of the recorded pool, overall accuracy):

| Sweep | Values (overall accuracy) |
|---|---|
| η (n=8) Think@n raw | 25% → 26.7%, η=50% → 31.7%, η=75% → 31.7% |
| n (η=50%) Cons@n | n=2 → 25.0%, n=4 → 31.7%, n=8 → 31.7% |
| n (η=50%) Think@n raw | n=2 → 21.7%, n=4 → 25.0%, n=8 → 31.7% |

Assessment: **directionally reproduced for η, not for the widening gap.**
Very aggressive filtering (η = 25%) hurts, η = 50% is at least as good
as η = 75% — consistent with the paper’s trade-off story. Think@n-raw
gains monotonically with n in this pool, but the Cons@n gap does not
widen monotonically (Think−Cons gaps: −3.3, −6.7, 0.0 points); at n = 8
it reaches parity.

**Dedicated 16-sample child — completed after sandbox restart.** The
scale child (`orx/scale-to-16-samples-per-problem`, snapshot 5bf3e17)
resumed from the baseline pool (480 records, samples 0–7, restored
from the GitHub `results/baseline/` checkpoint into a fresh MoLab
sandbox after the first sandbox terminated with HTTP 410) and
generated only missing indices 8–15 with offset seeds (960 records
total; sample accuracy 20.8% / 19.8%, truncated 83.8% / 83.8%).

Correlations are essentially unchanged by doubling the pool:
final-norm DTR binned r 0.83 (AIME 2024) / 0.39 (AIME 2025) vs 0.85 /
0.37 at n = 8, pointwise 0.32 / 0.08 vs 0.31 / 0.10; self-certainty
pointwise 0.13 / 0.44 vs 0.14 / 0.44; token-count binned ≈ −1.00 on
both (truncation artifact persists). Think@n does **not** widen its
advantage at n = 16: Cons@n improves to 35.0% overall (AIME 2024
43.3%, AIME 2025 26.7%) while Think@n-raw stays at 31.7% (40.0% /
23.3%, identical to its n = 8 accuracies), reopening a −3.3-point gap
at 49.4% of Cons@n cost (32.00k vs 63.21k tokens per problem). The
paper’s Appendix C claim that the Think@n advantage widens with n is
therefore not reproduced in this pool; the η = 50% operating point and
the roughly-halved cost are reproduced at both pool sizes.

## Qualitative check — JSD heatmap

![Heatmaps](images/jsd_heatmaps.svg)

Figure 4. Per-token JSD to the final layer across layers for the first
correct sample per benchmark (first 256 generated tokens; final-norm
projection), the analogue of the paper’s Figure 2. Distributions are
far from the final layer in early layers and approach it near the last
layers, with token-to-token heterogeneity — the same qualitative
pattern the paper’s power analysis relies on. Because 83–85% of traces
truncate, these first-correct samples are atypical completions.

## Cross-model child (Qwen3-4B-Thinking-2507)

Scoped before its first answered run to the first 10 problems per
benchmark (160 samples) at an 8192-token cap with top-k = 20 sampling,
because probes showed Qwen3-4B-Thinking traces run roughly 5900 tokens
on the easiest problem and 0/40 traces completed at a 4096 cap (endless
verification loops). Even at 8192, truncation is 76.3% (AIME 2024
subset) and 95.0% (AIME 2025 subset); sample accuracy is 26.3% / 11.3%.

Claim 1 on this child: final-norm DTR is the strongest scorer on the
AIME 2024 subset (binned r = 0.88, pointwise r = 0.37; KL-norm similar
at 0.91 / 0.40) but negatively associated on the AIME 2025 subset
(binned −0.39, pointwise −0.14), where confidence baselines are
positive (pointwise 0.22–0.28). Token-count binned correlations are
again ≈ −0.99 on both subsets, driven by truncation pile-up at the cap.
Notably, the raw Eq. (1) projection does **not** saturate on Qwen3
(mean DTR 0.75), unlike on R1-Distill-Qwen-7B (mean 0.999) — the raw
logit lens’s behaviour is architecture-dependent, which itself
undermines reading Eq. (1) as a complete implementation specification.

Claim 3 on this child: every aggregation method ties Cons@n per
benchmark (AIME 2024 subset 30.0%, AIME 2025 subset 20.0%; overall
25.0%), including both Think@n variants, at 50.0% of Cons@n cost for
Think@n-raw (32.07k vs 64.16k tokens per problem). With only 10 problems
per benchmark these ties are coarse (one problem = 10 points), but the
cost-matching pattern from the baseline repeats.

Assessment: the cross-model child supports the Think@n cost-matching
pattern and the truncation-confound diagnosis, but does not rescue the
strong form of Claim 1: final-norm DTR is best-in-class on one subset
and negative on the other, in a regime where 76–95% of traces truncate.

## Runtime and reproducibility

- Hardware: NVIDIA RTX PRO 6000 Blackwell Server Edition (MoLab kernel,
  96 GB VRAM).
- Baseline wall time: about 108 minutes for generation plus metrics
  (480 samples); summed per-sample metric compute recorded in the data
  is 2027 s. Model/dataset downloads were cached from smoke runs.
- Scoring: 5-bin Pearson correlations as in the paper, plus sample-level
  point-biserial correlations alongside in `data/summary.json`.
  Bins are equal-count (rank-based) to handle the heavy ties created by
  the 4096-token cap; the paper’s quantile binning on untied scores is
  equivalent there.
- Experiment branches: `orx/baseline-dtr-reproduction-r1-distill-qwen-7b-aim`
  (snapshot commit 7e0bf01 executed on MoLab from the GitHub clone),
  `orx/qwen3-4b-thinking-model-swap`, `orx/scale-to-16-samples-per-problem`.
  Note on orx accounting: MoLab is not an orx compute backend, so runs
  were launched by executing the fixed run command
  (`python -m deep_thinking_reproduction --config configs/baseline.json
  --output-dir results`) in the MoLab kernel on the committed snapshot,
  per the explicit MoLab compute instruction, rather than via
  `orx exp run` (which could only target local or Modal compute).
- Child runtimes (MoLab wall time): Qwen3 child about 95 minutes for
  160 samples at the 8192 cap; scale child about 110 minutes of new
  generation-plus-metrics for samples 8–15 in a second MoLab sandbox
  (the first sandbox terminated with HTTP 410 mid-run; the baseline
  checkpoint was restored from GitHub `results/baseline/`).
- Data: local `data/` holds `samples.jsonl` (480 records: full DTR γ×ρ
  grids per distance variant, confidence metrics, answers, lengths,
  truncation flags), `summary.json`, `heatmaps.json`, plus `qwen/` and
  `scale16/` subfolders. The same files are committed under
  `results/baseline/`, `results/qwen/`, and `results/scale16/` in the
  GitHub repository.

## Limitations

- Model scale substitution (7B vs 20B–120B) and fewer samples (8 vs
  25/48) reduce precision; all correlations are single-seed.
- HMMT 2025 and GPQA-Diamond are not covered; Appendix B (reasoning
  levels) is not covered because the distilled model has no
  reasoning-level controls.
- The truncation regime (83–85% at the 4096 cap) confounds length-based
  correlations and depresses absolute accuracy far below published
  R1-distill numbers; Claim 1 magnitudes should not be compared
  numerically to Table 1.
- Eq. (1) omits any final-norm step and the JSD log base is unstated.
  Under the literal raw projection DTR saturates (mean ≈ 0.999) and
  γ = 0.75 is degenerate under natural-log JSD; the final-norm,
  log-base-2 reading is the one consistent with the paper’s figures,
  but the paper does not specify either choice.
