from __future__ import annotations

from dataclasses import dataclass

from deep_thinking_reproduction.config import ExperimentConfig


@dataclass(frozen=True)
class Problem:
    benchmark: str
    index: int
    text: str
    answer: str


def load_problems(config: ExperimentConfig) -> list[Problem]:
    from datasets import load_dataset

    problems: list[Problem] = []
    for benchmark in config.benchmarks:
        dataset = load_dataset(benchmark.dataset_id)
        split_name = "train" if "train" in dataset else list(dataset.keys())[0]
        rows = dataset[split_name]
        for position in range(min(config.n_problems, len(rows))):
            row = rows[position]
            problems.append(
                Problem(
                    benchmark=benchmark.name,
                    index=int(position),
                    text=str(row[benchmark.problem_field]).strip(),
                    answer=str(row[benchmark.answer_field]).strip(),
                )
            )
    return problems
