# Think Deep, Not Just Long — a reproduction

This repository re-tests the main claims of the paper
[“Think Deep, Not Just Long” (arXiv:2602.13517)](https://arxiv.org/abs/2602.13517).

## What the paper claims

Chat models often “think longer” by writing long chains of reasoning.
The paper asks: does a longer answer mean the model thought harder?

Their answer is no. Length alone is a poor sign of good thinking.
Instead, they look inside the model. For each token they generate, they
check whether the model’s internal prediction settled early or kept
changing in the deeper layers. Tokens that settle late are called
“deep-thinking tokens”. The share of such tokens is the
**deep-thinking ratio (DTR)**.

Then they use DTR to pick good answers: generate several answers,
keep the ones with high DTR, and vote among those. They call this
**Think@n**. The paper reports that Think@n is as accurate as the
usual method (voting over all answers) while using about half the
computing cost.

## What we did

We repeated the experiments at a smaller scale, on a remote GPU
(MoLab). Nothing was run on a laptop.

|  | Paper | This reproduction |
|---|---|---|
| Model | Very large (20B–120B parameters) | 7B-parameter model (plus a 4B cross-check) |
| Test questions | AIME 2024/2025, HMMT, GPQA | AIME 2024 and 2025 (30 questions each) |
| Answers per question | 25–48 | 8, and 16 in one extra run |
| Answer length limit | Very long | 4096 tokens (8192 for the 4B model) |

Most answers hit that length limit without finishing. The paper’s
models often write far longer answers, so our numbers are a smaller,
noisier version of theirs — not a direct copy.

## What we found

Full details, tables, and charts are in [REPORT.md](REPORT.md).
In short:

- **Think@n works as advertised on cost.** It matched the standard
  voting method’s accuracy (31.7% vs 31.7%) using about half the
  tokens. This held in all three runs.
- **DTR is a weak signal here.** It pointed the right way on some
  tests and the wrong way on others, and simple confidence scores
  sometimes beat it. The paper’s strong, consistent result did not
  fully appear at our smaller scale.
- **One paper detail is underspecified.** The paper’s settings only
  make sense if its distance measure uses log base 2. With the more
  common natural log, one of its settings collapses to zero.

## Repository layout

- `deep_thinking_reproduction/` — the code (data loading, answer
  generation, DTR measurement, scoring)
- `configs/` — settings for the baseline and a quick smoke test
- `results/baseline/`, `results/qwen/`, `results/scale16/` — raw
  results of the three runs
- `REPORT.md` — the full claim-by-claim report
- `images/` — charts used in the report

## Running it

```bash
python -m deep_thinking_reproduction --config configs/baseline.json --output-dir results
```

This writes one record per generated answer (`samples.jsonl`) and a
summary of all correlations and Think@n scores (`summary.json`).
It needs a GPU and downloads the model and datasets automatically.
