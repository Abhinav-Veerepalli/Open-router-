from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, MutableMapping, Optional, TypedDict, Union


class ModelSpec(TypedDict):
    cost_per_token: float
    latency: float
    quality_score: float


class ModelSelectionResult(TypedDict, total=False):
    model_name: str
    model: ModelSpec
    score: float
    weights: Dict[str, float]


# Mock registry: values are illustrative only.
#
# - `cost_per_token`: lower is better
# - `latency`: lower is better (seconds)
# - `quality_score`: higher is better (typically 0..1)
MODELS: Dict[str, ModelSpec] = {
    "cheap_model": {"cost_per_token": 0.0000010, "latency": 0.15, "quality_score": 0.65},
    "mid_model": {"cost_per_token": 0.0000030, "latency": 0.28, "quality_score": 0.82},
    "expensive_model": {
        "cost_per_token": 0.0000060,
        "latency": 0.50,
        "quality_score": 0.92,
    },
}


DEFAULT_WEIGHTS_BY_COMPLEXITY: Dict[str, Dict[str, float]] = {
    # For simple prompts: prioritize cost and keep latency reasonable.
    "simple": {"quality": 0.20, "cost": 0.60, "latency": 0.20},
    # For medium prompts: balance quality with cost/latency.
    "medium": {"quality": 0.40, "cost": 0.40, "latency": 0.20},
    # For complex prompts: prioritize quality most.
    "complex": {"quality": 0.70, "cost": 0.20, "latency": 0.10},
}


def _normalize_inverse(value: float, min_value: float, max_value: float) -> float:
    """Normalize to [0,1] where lower `value` becomes higher score."""
    if max_value <= min_value:
        return 1.0
    # lower is better -> invert
    return (max_value - value) / (max_value - min_value)


def _normalize(value: float, min_value: float, max_value: float) -> float:
    """Normalize to [0,1] where higher `value` becomes higher score."""
    if max_value <= min_value:
        return 1.0
    return (value - min_value) / (max_value - min_value)


def _resolve_prompt_complexity(
    prompt_complexity: Union[str, int]
) -> str:
    if isinstance(prompt_complexity, int):
        # align with preprocessing label order: simple=0, medium=1, complex=2
        mapping = {0: "simple", 1: "medium", 2: "complex"}
        if prompt_complexity not in mapping:
            raise ValueError(f"Unknown prompt_complexity id: {prompt_complexity}")
        return mapping[prompt_complexity]

    value = str(prompt_complexity).strip().lower()
    if value not in DEFAULT_WEIGHTS_BY_COMPLEXITY:
        raise ValueError(
            f"Unknown prompt_complexity '{prompt_complexity}'. "
            f"Expected one of {sorted(DEFAULT_WEIGHTS_BY_COMPLEXITY.keys())}."
        )
    return value


def _score_model(
    model: ModelSpec,
    *,
    cost_min: float,
    cost_max: float,
    latency_min: float,
    latency_max: float,
    quality_min: float,
    quality_max: float,
    weights: Mapping[str, float],
) -> float:
    # Convert metrics to comparable "higher is better" scores in [0,1]
    cost_score = _normalize_inverse(model["cost_per_token"], cost_min, cost_max)
    latency_score = _normalize_inverse(model["latency"], latency_min, latency_max)

    # quality_score is already [0..1] in our mock specs, but normalize anyway
    quality_score = _normalize(model["quality_score"], quality_min, quality_max)

    return (
        weights["quality"] * quality_score
        + weights["cost"] * cost_score
        + weights["latency"] * latency_score
    )


def select_best_model(
    prompt_complexity: Union[str, int],
    *,
    models: Mapping[str, ModelSpec] = MODELS,
    weights_by_complexity: Mapping[str, Mapping[str, float]] = DEFAULT_WEIGHTS_BY_COMPLEXITY,
    weights: Optional[Mapping[str, float]] = None,
) -> ModelSelectionResult:
    """Select the best model based on weighted cost/latency/quality.

    `prompt_complexity` can be: 'simple' | 'medium' | 'complex' (or int 0..2).
    """
    complexity_key = _resolve_prompt_complexity(prompt_complexity)
    chosen_weights = dict(weights) if weights is not None else dict(weights_by_complexity[complexity_key])

    # Basic validation / normalization of weights
    required = {"quality", "cost", "latency"}
    missing = required.difference(chosen_weights.keys())
    if missing:
        raise ValueError(f"Weights missing keys: {sorted(missing)}")
    total = float(chosen_weights["quality"] + chosen_weights["cost"] + chosen_weights["latency"])
    if total <= 0:
        raise ValueError("Weights sum must be > 0")
    # Normalize so formula is stable even if user passes arbitrary scale.
    for k in list(chosen_weights.keys()):
        chosen_weights[k] = float(chosen_weights[k]) / total

    cost_values = [m["cost_per_token"] for m in models.values()]
    latency_values = [m["latency"] for m in models.values()]
    quality_values = [m["quality_score"] for m in models.values()]

    cost_min, cost_max = min(cost_values), max(cost_values)
    latency_min, latency_max = min(latency_values), max(latency_values)
    quality_min, quality_max = min(quality_values), max(quality_values)

    best_name: Optional[str] = None
    best_score: float = float("-inf")

    for name, model in models.items():
        s = _score_model(
            model,
            cost_min=cost_min,
            cost_max=cost_max,
            latency_min=latency_min,
            latency_max=latency_max,
            quality_min=quality_min,
            quality_max=quality_max,
            weights=chosen_weights,
        )
        if s > best_score:
            best_score = s
            best_name = name

    assert best_name is not None
    return {
        "model_name": best_name,
        "model": dict(models[best_name]),
        "score": best_score,
        "weights": chosen_weights,
    }

