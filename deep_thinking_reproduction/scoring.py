from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np


def format_number(value: float) -> str:
    return "%g" % value


def pearson(values: list[float], outcomes: list[float]) -> float | None:
    if len(values) < 3:
        return None
    x = np.asarray(values, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    if float(x.std()) == 0.0 or float(y.std()) == 0.0:
        return None
    result = float(np.corrcoef(x, y)[0, 1])
    if math.isnan(result):
        return None
    return result


def binned_correlation(
    values: list[float], correct: list[bool], n_bins: int = 5
) -> float | None:
    if len(values) < n_bins:
        return None
    order = np.argsort(np.asarray(values, dtype=float), kind="stable")
    sorted_values = np.asarray(values, dtype=float)[order]
    sorted_correct = np.asarray(correct, dtype=float)[order]
    groups = np.array_split(np.arange(len(values)), n_bins)
    bin_means = [float(sorted_values[group].mean()) for group in groups if len(group)]
    bin_accuracies = [
        float(sorted_correct[group].mean()) for group in groups if len(group)
    ]
    return pearson(bin_means, bin_accuracies)


def get_dtr(record: dict, variant: str, gamma: float, rho: float) -> float:
    return float(
        record["dtr"][variant][format_number(gamma)][format_number(rho)]
    )


def get_prefix_dtr(record: dict, variant: str, gamma: float, rho: float) -> float:
    return float(
        record["dtr"][variant][format_number(gamma)]["prefix"][
            format_number(rho)
        ]
    )


def scorer_values(record: dict, gamma: float, rho: float) -> dict[str, float]:
    logprob = float(record["logprob"])
    perplexity = math.exp(max(-50.0, min(50.0, -logprob)))
    return {
        "token_count": float(record["n_tokens"]),
        "reverse_token_count": -float(record["n_tokens"]),
        "log_probability": logprob,
        "negative_perplexity": -perplexity,
        "negative_entropy": -float(record["entropy"]),
        "self_certainty": float(record["self_certainty"]),
        "dtr_jsd_raw": get_dtr(record, "jsd_raw", gamma, rho),
        "dtr_jsd_norm": get_dtr(record, "jsd_norm", gamma, rho),
        "dtr_kl_raw": get_dtr(record, "kl_raw", gamma, rho),
        "dtr_kl_norm": get_dtr(record, "kl_norm", gamma, rho),
        "dtr_cos": get_dtr(record, "cos", gamma, rho),
    }


def benchmark_correlations(
    records: list[dict], gamma: float, rho: float
) -> dict:
    correct = [bool(record["correct"]) for record in records]
    names = list(scorer_values(records[0], gamma, rho).keys()) if records else []
    rows: dict = {}
    for name in names:
        values = [scorer_values(record, gamma, rho)[name] for record in records]
        rows[name] = {
            "binned_r": binned_correlation(values, correct),
            "pointwise_r": pearson(values, [1.0 if item else 0.0 for item in correct]),
            "mean": float(np.mean(values)) if values else None,
        }
    return {
        "n_samples": len(records),
        "accuracy": float(np.mean(correct)) if correct else None,
        "mean_n_tokens": float(np.mean([record["n_tokens"] for record in records]))
        if records
        else None,
        "truncated_fraction": float(
            np.mean([1.0 if record["truncated"] else 0.0 for record in records])
        )
        if records
        else None,
        "scorers": rows,
    }


def hyperparameter_sweep(records: list[dict], config_values: dict) -> dict:
    gammas = [float(value) for value in config_values["gammas"]]
    rhos = [float(value) for value in config_values["rhos"]]
    base_gamma = 0.5
    base_rho = 0.85
    correct = [bool(record["correct"]) for record in records]
    sweep: dict = {}
    for variant in ("jsd_raw", "jsd_norm"):
        gamma_rows = {}
        for gamma in gammas:
            values = [get_dtr(record, variant, gamma, base_rho) for record in records]
            gamma_rows[format_number(gamma)] = {
                "binned_r": binned_correlation(values, correct),
                "pointwise_r": pearson(
                    values, [1.0 if item else 0.0 for item in correct]
                ),
                "dtr_range": float(max(values) - min(values)) if values else None,
                "dtr_mean": float(np.mean(values)) if values else None,
            }
        rho_rows = {}
        for rho in rhos:
            values = [get_dtr(record, variant, base_gamma, rho) for record in records]
            rho_rows[format_number(rho)] = {
                "binned_r": binned_correlation(values, correct),
                "pointwise_r": pearson(
                    values, [1.0 if item else 0.0 for item in correct]
                ),
                "dtr_range": float(max(values) - min(values)) if values else None,
                "dtr_mean": float(np.mean(values)) if values else None,
            }
        sweep[variant] = {"gamma_sweep_rho_085": gamma_rows, "rho_sweep_gamma_05": rho_rows}
    return sweep


def majority_answer(answers: list[str | None]) -> str | None:
    present = [answer for answer in answers if answer is not None]
    if not present:
        return None
    counts = Counter(present)
    best_count = max(counts.values())
    for answer in present:
        if counts[answer] == best_count:
            return answer
    return present[0]


def select_count(n_samples: int, fraction: float) -> int:
    return max(1, min(n_samples, int(round(fraction * n_samples))))


def problem_outcomes(
    group: list[dict], gold: str, gamma: float, rho: float, eta: float
) -> dict:
    ordered = sorted(group, key=lambda record: int(record["sample_idx"]))
    n_samples = len(ordered)
    keep = select_count(n_samples, eta)

    def vote(selected: list[dict]) -> bool:
        answer = majority_answer(
            [record["extracted_answer"] for record in selected]
        )
        if answer is None:
            return False
        try:
            return abs(float(answer) - float(gold)) < 1e-9
        except ValueError:
            return answer == gold

    by_length_desc = sorted(ordered, key=lambda record: -int(record["n_tokens"]))
    by_length_asc = sorted(ordered, key=lambda record: int(record["n_tokens"]))
    by_think_raw = sorted(
        ordered,
        key=lambda record: -get_prefix_dtr(record, "jsd_raw", gamma, rho),
    )
    by_think_norm = sorted(
        ordered,
        key=lambda record: -get_prefix_dtr(record, "jsd_norm", gamma, rho),
    )
    by_self_certainty = sorted(
        ordered, key=lambda record: -float(record["prefix_self_certainty"])
    )
    total_tokens = sum(int(record["n_tokens"]) for record in ordered)
    shortest = by_length_asc[:keep]
    longest_shortest = max(int(record["n_tokens"]) for record in shortest)
    outcomes = {
        "cons": vote(ordered),
        "mean_accuracy": float(np.mean([record["correct"] for record in ordered])),
        "long": vote(by_length_desc[:keep]),
        "short": vote(shortest),
        "self_certainty": vote(by_self_certainty[:keep]),
        "think_jsd_raw": vote(by_think_raw[:keep]),
        "think_jsd_norm": vote(by_think_norm[:keep]),
    }
    think_selected = by_think_raw[:keep]
    self_selected = by_self_certainty[:keep]
    prefix_overhead_all = sum(
        min(50, int(record["n_tokens"])) for record in ordered
    )
    costs = {
        "cons_paper": float(total_tokens),
        "short_paper": float(
            sum(int(record["n_tokens"]) for record in shortest)
            + longest_shortest * keep
        ),
        "short_corrected": float(
            sum(int(record["n_tokens"]) for record in shortest)
            + longest_shortest * (n_samples - keep)
        ),
        "think_jsd_raw_paper": float(
            sum(int(record["n_tokens"]) for record in think_selected) + 50 * keep
        ),
        "think_jsd_raw_corrected": float(
            sum(int(record["n_tokens"]) for record in think_selected)
            + prefix_overhead_all
        ),
        "self_certainty_paper": float(
            sum(int(record["n_tokens"]) for record in self_selected) + 50 * keep
        ),
        "self_certainty_corrected": float(
            sum(int(record["n_tokens"]) for record in self_selected)
            + prefix_overhead_all
        ),
    }
    return {"accuracy": outcomes, "cost_tokens": costs}


def think_at_n_summary(
    records: list[dict], gamma: float, rho: float, eta: float = 0.5
) -> dict:
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    gold_by_problem: dict[tuple[str, int], str] = {}
    for record in records:
        key = (str(record["benchmark"]), int(record["problem_idx"]))
        grouped[key].append(record)
        gold_by_problem[key] = str(record["gold_answer"])
    per_benchmark: dict = {}
    overall_accuracy: dict[str, list[float]] = defaultdict(list)
    overall_cost: dict[str, list[float]] = defaultdict(list)
    for key in sorted(grouped.keys()):
        result = problem_outcomes(
            grouped[key], gold_by_problem[key], gamma, rho, eta
        )
        benchmark = key[0]
        bucket = per_benchmark.setdefault(
            benchmark,
            {
                "n_problems": 0,
                "accuracy": defaultdict(list),
                "cost_k_tokens": defaultdict(list),
            },
        )
        bucket["n_problems"] += 1
        for name, value in result["accuracy"].items():
            numeric = float(value)
            bucket["accuracy"][name].append(numeric)
            overall_accuracy[name].append(numeric)
        for name, value in result["cost_tokens"].items():
            bucket["cost_k_tokens"][name].append(float(value) / 1000.0)
            overall_cost[name].append(float(value) / 1000.0)
    benchmark_summary = {}
    for benchmark, bucket in per_benchmark.items():
        benchmark_summary[benchmark] = {
            "n_problems": bucket["n_problems"],
            "accuracy": {
                name: float(np.mean(values))
                for name, values in bucket["accuracy"].items()
            },
            "cost_k_tokens": {
                name: float(np.mean(values))
                for name, values in bucket["cost_k_tokens"].items()
            },
        }
    return {
        "eta": eta,
        "n_samples_per_problem": int(
            np.mean([len(group) for group in grouped.values()])
        )
        if grouped
        else 0,
        "per_benchmark": benchmark_summary,
        "overall_accuracy": {
            name: float(np.mean(values)) for name, values in overall_accuracy.items()
        },
        "overall_cost_k_tokens": {
            name: float(np.mean(values)) for name, values in overall_cost.items()
        },
    }


def think_at_n_sweeps(records: list[dict], gamma: float, rho: float) -> dict:
    sweeps: dict = {}
    for eta in (0.25, 0.5, 0.75):
        sweeps[f"eta_{format_number(eta)}"] = think_at_n_summary(
            records, gamma, rho, eta=eta
        )
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for record in records:
        grouped[(str(record["benchmark"]), int(record["problem_idx"]))].append(record)
    max_n = max((len(group) for group in grouped.values()), default=0)
    n_rows: dict = {}
    for n_value in sorted({2, 4, max_n}):
        if n_value > max_n or n_value <= 0:
            continue
        subset = [
            record
            for group in grouped.values()
            for record in sorted(group, key=lambda item: int(item["sample_idx"]))[
                :n_value
            ]
        ]
        n_rows[f"n_{n_value}"] = think_at_n_summary(subset, gamma, rho, eta=0.5)
    sweeps["n_sweep"] = n_rows
    return sweeps
