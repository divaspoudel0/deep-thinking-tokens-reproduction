from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class BenchmarkConfig:
    name: str
    dataset_id: str
    problem_field: str = "problem"
    answer_field: str = "answer"


@dataclass(frozen=True)
class ExperimentConfig:
    model_id: str
    benchmarks: tuple[BenchmarkConfig, ...]
    n_problems: int
    n_samples: int
    max_new_tokens: int
    temperature: float
    top_p: float
    seed: int
    batch_size: int
    gammas: tuple[float, ...]
    rhos: tuple[float, ...]
    prefix_length: int
    metric_chunk_tokens: int
    dtype: str = "bfloat16"
    top_k: int = 0

    @classmethod
    def from_dict(cls, raw: dict) -> ExperimentConfig:
        benchmarks = tuple(
            BenchmarkConfig(
                name=str(item["name"]),
                dataset_id=str(item["dataset_id"]),
                problem_field=str(item.get("problem_field", "problem")),
                answer_field=str(item.get("answer_field", "answer")),
            )
            for item in raw["benchmarks"]
        )
        return cls(
            model_id=str(raw["model_id"]),
            benchmarks=benchmarks,
            n_problems=int(raw["n_problems"]),
            n_samples=int(raw["n_samples"]),
            max_new_tokens=int(raw["max_new_tokens"]),
            temperature=float(raw["temperature"]),
            top_p=float(raw["top_p"]),
            seed=int(raw["seed"]),
            batch_size=int(raw["batch_size"]),
            gammas=tuple(float(value) for value in raw["gammas"]),
            rhos=tuple(float(value) for value in raw["rhos"]),
            prefix_length=int(raw["prefix_length"]),
            metric_chunk_tokens=int(raw["metric_chunk_tokens"]),
            dtype=str(raw.get("dtype", "bfloat16")),
            top_k=int(raw.get("top_k", 0)),
        )

    @classmethod
    def from_path(cls, path: str | Path) -> ExperimentConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def to_dict(self) -> dict:
        return asdict(self)
