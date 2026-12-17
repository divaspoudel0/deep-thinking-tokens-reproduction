from __future__ import annotations

from dataclasses import dataclass

import torch

from deep_thinking_reproduction.config import ExperimentConfig
from deep_thinking_reproduction.prompts import build_math_prompt
from deep_thinking_reproduction.problems import Problem


@dataclass(frozen=True)
class GeneratedSample:
    token_ids: list[int]
    truncated: bool


def load_tokenizer_and_model(config: ExperimentConfig, device: torch.device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    dtype = torch.bfloat16 if config.dtype == "bfloat16" else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(config.model_id, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            config.model_id, torch_dtype=dtype
        )
    model = model.to(device)
    model.eval()
    return tokenizer, model


def stop_token_ids(tokenizer) -> list[int]:
    candidates = [tokenizer.eos_token_id]
    for token in ("<|im_end|>", "<|end_of_text|>"):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if isinstance(token_id, int) and token_id >= 0:
            candidates.append(token_id)
    return sorted({int(candidate) for candidate in candidates if candidate is not None})


def trim_completion(token_ids: list[int], stops: set[int], max_new_tokens: int):
    for position, token_id in enumerate(token_ids):
        if token_id in stops:
            return token_ids[: position + 1], False
    return token_ids, len(token_ids) >= max_new_tokens


class ProblemGenerator:
    def __init__(self, tokenizer, model, config: ExperimentConfig, device):
        self.tokenizer = tokenizer
        self.model = model
        self.config = config
        self.device = device
        self.stops = set(stop_token_ids(tokenizer))

    def prompt_ids(self, problem: Problem) -> list[int]:
        prompt_text = build_math_prompt(problem.text)
        messages = [{"role": "user", "content": prompt_text}]
        if self.tokenizer.chat_template is not None:
            encoded = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True
            )
            if hasattr(encoded, "keys") and "input_ids" in encoded:
                encoded = encoded["input_ids"]
            if encoded and isinstance(encoded[0], (list, tuple)):
                encoded = encoded[0]
            return [int(value) for value in encoded]
        encoded = self.tokenizer(prompt_text, add_special_tokens=True)
        return [int(value) for value in encoded["input_ids"]]

    def generate_for_problem(
        self, problem: Problem, global_problem_index: int
    ) -> list[GeneratedSample]:
        prompt_ids = self.prompt_ids(problem)
        torch.manual_seed(self.config.seed + global_problem_index)
        samples: list[GeneratedSample] = []
        remaining = self.config.n_samples
        while remaining > 0:
            count = min(self.config.batch_size, remaining)
            input_ids = torch.tensor(
                [prompt_ids] * count, dtype=torch.long, device=self.device
            )
            attention_mask = torch.ones_like(input_ids)
            generate_kwargs = {
                "max_new_tokens": self.config.max_new_tokens,
                "do_sample": True,
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "num_return_sequences": 1,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": sorted(self.stops),
            }
            if self.config.top_k > 0:
                generate_kwargs["top_k"] = self.config.top_k
            with torch.no_grad():
                generated = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    **generate_kwargs,
                )
            prompt_width = input_ids.shape[1]
            for row in generated:
                completion = [int(value) for value in row[prompt_width:].tolist()]
                trimmed, truncated = trim_completion(
                    completion, self.stops, self.config.max_new_tokens
                )
                samples.append(
                    GeneratedSample(token_ids=trimmed, truncated=truncated)
                )
            remaining -= count
        return samples
