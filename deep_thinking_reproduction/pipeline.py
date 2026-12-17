from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from deep_thinking_reproduction.answers import answers_match, extract_boxed
from deep_thinking_reproduction.config import ExperimentConfig
from deep_thinking_reproduction.generation import (
    ProblemGenerator,
    load_tokenizer_and_model,
)
from deep_thinking_reproduction.metrics import (
    compute_sequence_distances,
    summarize_distances,
)
from deep_thinking_reproduction.problems import Problem, load_problems
from deep_thinking_reproduction.scoring import (
    benchmark_correlations,
    hyperparameter_sweep,
    think_at_n_summary,
    think_at_n_sweeps,
)


def emit_progress(event: dict) -> None:
    print("::orx:: " + json.dumps(event), flush=True)


def load_checkpoint(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def record_key(record: dict) -> tuple[str, int, int]:
    return (
        str(record["benchmark"]),
        int(record["problem_idx"]),
        int(record["sample_idx"]),
    )


def build_sample_record(
    problem: Problem,
    sample_idx: int,
    generator: ProblemGenerator,
    prompt_ids: list[int],
    completion_ids: list[int],
    truncated: bool,
    config: ExperimentConfig,
    started: float,
) -> tuple[dict, dict | None]:
    metrics = compute_sequence_distances(
        generator.model,
        prompt_ids,
        completion_ids,
        config.metric_chunk_tokens,
        config.prefix_length,
    )
    text = generator.tokenizer.decode(completion_ids)
    extracted = extract_boxed(text)
    dtr = summarize_distances(
        metrics.distances,
        config.gammas,
        config.rhos,
        config.prefix_length,
    )
    record = {
        "benchmark": problem.benchmark,
        "problem_idx": problem.index,
        "sample_idx": sample_idx,
        "gold_answer": problem.answer,
        "extracted_answer": extracted,
        "correct": answers_match(extracted, problem.answer),
        "n_tokens": len(completion_ids),
        "truncated": truncated,
        "logprob": metrics.logprob,
        "entropy": metrics.entropy,
        "self_certainty": metrics.self_certainty,
        "prefix_logprob": metrics.prefix_logprob,
        "prefix_entropy": metrics.prefix_entropy,
        "prefix_self_certainty": metrics.prefix_self_certainty,
        "dtr": dtr,
        "text_excerpt": text[:400],
        "runtime_sec": time.time() - started,
    }
    heatmap = None
    if record["correct"]:
        heatmap = {
            "benchmark": problem.benchmark,
            "problem_idx": problem.index,
            "sample_idx": sample_idx,
            "n_tokens": len(completion_ids),
            "tokens_preview": metrics.distances["jsd_norm"][:256],
        }
    return record, heatmap


def hardware_name() -> str:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "cpu"


def run_experiment(config: ExperimentConfig, output_dir: str | Path) -> dict:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_path / "samples.jsonl"
    heatmap_path = output_path / "heatmaps.json"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    emit_progress(
        {
            "plan": [
                {"phase": "download"},
                {
                    "phase": "generate",
                    "of": config.n_problems * len(config.benchmarks),
                    "unit": "problems",
                },
                {
                    "phase": "metrics",
                    "of": config.n_problems
                    * len(config.benchmarks)
                    * config.n_samples,
                    "unit": "samples",
                },
                {"phase": "analysis"},
            ]
        }
    )
    emit_progress({"phase": "download", "step": 0, "of": 2, "unit": "items"})
    tokenizer, model = load_tokenizer_and_model(config, device)
    problems = load_problems(config)
    emit_progress({"phase": "download", "step": 2, "of": 2, "unit": "items"})
    generator = ProblemGenerator(tokenizer, model, config, device)
    existing = load_checkpoint(checkpoint_path)
    done = {record_key(record) for record in existing}
    heatmaps: list[dict] = []
    if heatmap_path.exists():
        heatmaps = json.loads(heatmap_path.read_text(encoding="utf-8"))
    heatmap_keys = {
        (str(item["benchmark"]), int(item["problem_idx"])) for item in heatmaps
    }
    samples_done = len(done)
    correct_done = sum(1 for record in existing if record["correct"])
    token_done = sum(int(record["n_tokens"]) for record in existing)
    total_samples = len(problems) * config.n_samples
    with checkpoint_path.open("a", encoding="utf-8") as checkpoint:
        for problem_position, problem in enumerate(problems):
            needed = [
                sample_idx
                for sample_idx in range(config.n_samples)
                if (problem.benchmark, problem.index, sample_idx) not in done
            ]
            if needed:
                generated = generator.generate_for_problem(
                    problem,
                    problem_position,
                    start_index=needed[0],
                    count=len(needed),
                )
                prompt_ids = generator.prompt_ids(problem)
                for offset, sample_idx in enumerate(needed):
                    sample = generated[offset]
                    started = time.time()
                    record, heatmap = build_sample_record(
                        problem,
                        sample_idx,
                        generator,
                        prompt_ids,
                        sample.token_ids,
                        sample.truncated,
                        config,
                        started,
                    )
                    checkpoint.write(json.dumps(record) + "\n")
                    checkpoint.flush()
                    samples_done += 1
                    if (
                        heatmap is not None
                        and problem.benchmark not in heatmap_keys
                    ):
                        heatmaps.append(heatmap)
                        heatmap_keys.add(problem.benchmark)
                        heatmap_path.write_text(
                            json.dumps(heatmaps), encoding="utf-8"
                        )
                    correct_done += 1 if record["correct"] else 0
                    token_done += int(record["n_tokens"])
                    emit_progress(
                        {
                            "phase": "metrics",
                            "step": samples_done,
                            "of": total_samples,
                            "unit": "samples",
                            "m": {
                                "accuracy": correct_done / samples_done,
                                "correct": 1.0 if record["correct"] else 0.0,
                                "n_tokens": float(record["n_tokens"]),
                            },
                        }
                    )
            emit_progress(
                {
                    "phase": "generate",
                    "step": problem_position + 1,
                    "of": len(problems),
                    "unit": "problems",
                }
            )
    emit_progress({"phase": "analysis", "step": 0, "of": 1, "unit": "tasks"})
    records = load_checkpoint(checkpoint_path)
    by_benchmark: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_benchmark[str(record["benchmark"])].append(record)
    gamma_main = 0.5
    rho_main = 0.85
    summary = {
        "config": config.to_dict(),
        "hardware": hardware_name(),
        "device": str(device),
        "n_records": len(records),
        "benchmarks": {
            name: benchmark_correlations(group, gamma_main, rho_main)
            for name, group in sorted(by_benchmark.items())
        },
        "hyperparameter_sweep": {
            name: hyperparameter_sweep(group, config.to_dict())
            for name, group in sorted(by_benchmark.items())
        },
        "think_at_n": think_at_n_summary(records, gamma_main, rho_main, eta=0.5),
        "think_at_n_sweeps": think_at_n_sweeps(records, gamma_main, rho_main),
        "total_runtime_sec": sum(
            float(record.get("runtime_sec", 0.0)) for record in records
        ),
    }
    summary_path = output_path / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    emit_progress({"phase": "analysis", "step": 1, "of": 1, "unit": "tasks"})
    print("SUMMARY_JSON_BEGIN", flush=True)
    print(json.dumps(summary), flush=True)
    print("SUMMARY_JSON_END", flush=True)
    return summary
