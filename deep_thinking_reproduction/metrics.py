from __future__ import annotations

import math
from dataclasses import dataclass

import torch


DISTANCE_VARIANTS = ("jsd_raw", "jsd_norm", "kl_raw", "kl_norm", "cos")


@dataclass
class SequenceMetrics:
    logprob: float
    entropy: float
    self_certainty: float
    prefix_logprob: float
    prefix_entropy: float
    prefix_self_certainty: float
    distances: dict[str, list[list[float]]]


def format_number(value: float) -> str:
    return "%g" % value


def lm_head_weight(model) -> torch.Tensor:
    if hasattr(model, "lm_head") and getattr(model.lm_head, "weight", None) is not None:
        return model.lm_head.weight
    return model.get_input_embeddings().weight


def final_norm_parameters(model):
    base = getattr(model, "model", None)
    candidates = []
    if base is not None:
        for name in ("norm", "final_norm", "ln_final"):
            candidate = getattr(base, name, None)
            if candidate is not None:
                candidates.append(candidate)
    if not candidates:
        raise ValueError("final norm module not found")
    norm = candidates[0]
    weight = getattr(norm, "weight", None)
    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
    return weight, float(eps)


def apply_final_norm(hidden: torch.Tensor, weight, eps: float) -> torch.Tensor:
    hidden_float = hidden.float()
    variance = hidden_float.pow(2).mean(dim=-1, keepdim=True)
    normalized = hidden_float * torch.rsqrt(variance + eps)
    if weight is not None:
        normalized = normalized * weight.float()
    return normalized.to(hidden.dtype)


def jsd_and_kl(
    final_probabilities: torch.Tensor,
    final_log_probabilities: torch.Tensor,
    final_entropy: torch.Tensor,
    layer_probabilities: torch.Tensor,
    layer_log_probabilities: torch.Tensor,
):
    mixture = 0.5 * (final_probabilities + layer_probabilities)
    mixture_entropy = -(mixture * mixture.clamp_min(1e-12).log()).sum(dim=-1)
    layer_entropy = -(layer_probabilities * layer_log_probabilities).sum(dim=-1)
    jsd = (mixture_entropy - 0.5 * final_entropy - 0.5 * layer_entropy).clamp_min(0.0)
    kl = (
        final_probabilities * (final_log_probabilities - layer_log_probabilities)
    ).sum(dim=-1)
    return jsd, kl.clamp_min(0.0)


@torch.no_grad()
def compute_sequence_distances(
    model,
    prompt_ids: list[int],
    completion_ids: list[int],
    chunk_tokens: int,
    prefix_length: int,
) -> SequenceMetrics:
    device = next(model.parameters()).device
    weight, eps = final_norm_parameters(model)
    unembedding = lm_head_weight(model)
    input_ids = torch.tensor(
        [prompt_ids + completion_ids], dtype=torch.long, device=device
    )
    with torch.no_grad():
        outputs = model(input_ids=input_ids, output_hidden_states=True)
    hidden_stack = torch.stack([state[0] for state in outputs.hidden_states])
    prompt_len = len(prompt_ids)
    n_completion = len(completion_ids)
    predicted_hidden = hidden_stack[:, prompt_len - 1 : prompt_len + n_completion - 1, :]
    layer_count = predicted_hidden.shape[0] - 1
    layer_hiddens = predicted_hidden[1:]
    final_hidden = predicted_hidden[-1]
    distances = {
        name: torch.zeros(
            (n_completion, layer_count), dtype=torch.float32, device=device
        )
        for name in DISTANCE_VARIANTS
    }
    targets = torch.tensor(completion_ids, dtype=torch.long, device=device)
    logprob_sum = 0.0
    entropy_sum = 0.0
    self_certainty_sum = 0.0
    prefix_logprob_sum = 0.0
    prefix_entropy_sum = 0.0
    prefix_self_certainty_sum = 0.0
    prefix_limit = max(1, min(prefix_length, n_completion))
    vocab_size = float(unembedding.shape[0])
    for start in range(0, n_completion, chunk_tokens):
        end = min(start + chunk_tokens, n_completion)
        chunk_final = final_hidden[start:end]
        chunk_targets = targets[start:end]
        final_normed = apply_final_norm(chunk_final, weight, eps)
        final_logits_norm = (final_normed @ unembedding.t()).float()
        log_probs_norm = torch.log_softmax(final_logits_norm, dim=-1)
        probs_norm = log_probs_norm.exp()
        token_logprob = log_probs_norm.gather(
            1, chunk_targets.unsqueeze(1)
        ).squeeze(1)
        token_entropy = -(probs_norm * log_probs_norm).sum(dim=-1)
        token_self_certainty = -(log_probs_norm + math.log(vocab_size)).mean(dim=-1)
        logprob_sum += float(token_logprob.sum().item())
        entropy_sum += float(token_entropy.sum().item())
        self_certainty_sum += float(token_self_certainty.sum().item())
        if start < prefix_limit:
            prefix_end = min(end, prefix_limit)
            prefix_slice_end = prefix_end - start
            prefix_logprob_sum += float(token_logprob[:prefix_slice_end].sum().item())
            prefix_entropy_sum += float(token_entropy[:prefix_slice_end].sum().item())
            prefix_self_certainty_sum += float(
                token_self_certainty[:prefix_slice_end].sum().item()
            )
        final_entropy_norm = token_entropy
        final_logits_raw = (chunk_final @ unembedding.t()).float()
        log_probs_raw_final = torch.log_softmax(final_logits_raw, dim=-1)
        probs_raw_final = log_probs_raw_final.exp()
        final_entropy_raw = -(probs_raw_final * log_probs_raw_final).sum(dim=-1)
        for layer in range(layer_count):
            layer_hidden = layer_hiddens[layer, start:end]
            layer_logits_raw = (layer_hidden @ unembedding.t()).float()
            log_probs_layer_raw = torch.log_softmax(layer_logits_raw, dim=-1)
            layer_probs_raw = log_probs_layer_raw.exp()
            jsd_raw, kl_raw = jsd_and_kl(
                probs_raw_final,
                log_probs_raw_final,
                final_entropy_raw,
                layer_probs_raw,
                log_probs_layer_raw,
            )
            distances["jsd_raw"][start:end, layer] = jsd_raw
            distances["kl_raw"][start:end, layer] = kl_raw
            layer_normed = apply_final_norm(layer_hidden, weight, eps)
            layer_logits_norm = (layer_normed @ unembedding.t()).float()
            log_probs_layer_norm = torch.log_softmax(layer_logits_norm, dim=-1)
            layer_probs_norm = log_probs_layer_norm.exp()
            jsd_norm, kl_norm = jsd_and_kl(
                probs_norm,
                log_probs_norm,
                final_entropy_norm,
                layer_probs_norm,
                log_probs_layer_norm,
            )
            distances["jsd_norm"][start:end, layer] = jsd_norm
            distances["kl_norm"][start:end, layer] = kl_norm
            cosine = torch.nn.functional.cosine_similarity(
                layer_hidden.float(), chunk_final.float(), dim=-1
            )
            distances["cos"][start:end, layer] = 1.0 - cosine
    distance_lists = {
        name: tensor.detach().cpu().float().tolist()
        for name, tensor in distances.items()
    }
    return SequenceMetrics(
        logprob=logprob_sum / n_completion,
        entropy=entropy_sum / n_completion,
        self_certainty=self_certainty_sum / n_completion,
        prefix_logprob=prefix_logprob_sum / prefix_limit,
        prefix_entropy=prefix_entropy_sum / prefix_limit,
        prefix_self_certainty=prefix_self_certainty_sum / prefix_limit,
        distances=distance_lists,
    )


def settling_depths(matrix: list[list[float]], gamma: float) -> list[int]:
    if not matrix:
        return []
    depths: list[int] = []
    for row in matrix:
        running = math.inf
        depth = len(row) - 1
        for layer, value in enumerate(row):
            running = min(running, float(value))
            if running <= gamma:
                depth = layer
                break
        depths.append(depth)
    return depths


def deep_thinking_ratio(
    depths: list[int], rho: float, layer_count: int, limit: int | None = None
) -> float:
    selected = depths if limit is None else depths[:limit]
    if not selected:
        return 0.0
    threshold = math.ceil(rho * layer_count) - 1
    deep = sum(1 for depth in selected if depth >= threshold)
    return deep / len(selected)


def summarize_distances(
    distances: dict[str, list[list[float]]],
    gammas: tuple[float, ...],
    rhos: tuple[float, ...],
    prefix_length: int,
) -> dict:
    summary: dict = {}
    for variant, matrix in distances.items():
        layer_count = len(matrix[0]) if matrix else 0
        variant_summary: dict = {}
        for gamma in gammas:
            depths = settling_depths(matrix, gamma)
            gamma_key = format_number(gamma)
            variant_summary[gamma_key] = {
                format_number(rho): deep_thinking_ratio(depths, rho, layer_count)
                for rho in rhos
            }
            variant_summary[gamma_key]["prefix"] = {
                format_number(rho): deep_thinking_ratio(
                    depths, rho, layer_count, limit=prefix_length
                )
                for rho in rhos
            }
            variant_summary[gamma_key]["mean_depth_fraction"] = (
                sum(depth + 1 for depth in depths) / (len(depths) * layer_count)
                if depths and layer_count
                else 0.0
            )
        summary[variant] = variant_summary
    return summary
