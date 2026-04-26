from __future__ import annotations
from prompt_router.llm_gateway import generate_response
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Protocol, TypedDict, Union
from .context_store import save_context

from .inference import DEFAULT_MODEL_DIR, predict_prompt
from .model_registry import MODELS, select_best_model

REASONING_OVERRIDE_KEYWORDS = (
    "derive",
    "prove",
    "design",
    "step by step",
    "optimize",
)


class DecisionOutput(TypedDict):
    selected_model: str
    predicted_complexity: str
    classifier_confidence: float
    estimated_cost: float
    estimated_latency: float
    model_details: Dict[str, Any]
    override_applied: bool


class PromptClassifierFn(Protocol):
    def __call__(self, prompt: str) -> Dict[str, object]: ...


def _estimate_tokens(prompt: str, *, tokens_per_char: float = 0.25) -> int:
    """Very lightweight token heuristic for cost estimation.

    This is intentionally simple to keep real-time inference fast.
    """
    if not prompt:
        return 1
    # tokens ~ chars * factor (roughly: 4 chars/token for English)
    return max(1, int(len(prompt) * tokens_per_char))


@dataclass(frozen=True)
class DecisionEngineConfig:
    # Only used when using the default classifier.
    model_dir: Union[str, Any] = DEFAULT_MODEL_DIR
    max_length: int = 96

    # Cost estimation heuristic.
    tokens_per_char: float = 0.25

    # If True, will include full model spec in `model_details`.
    include_model_details: bool = True

    # Optional override: weights by complexity or direct weights.
    weights_by_complexity: Optional[Dict[str, Dict[str, float]]] = None
    weights: Optional[Dict[str, float]] = None


class DecisionEngine:
    """OpenRouter decision engine.

    Steps:
      1) classify prompt complexity
      2) pick best model based on weighted cost/latency/quality scoring
      3) return model + estimates
    """

    def __init__(
        self,
        *,
        classifier: Optional[PromptClassifierFn] = None,
        registry_models: Dict[str, Dict[str, float]] = MODELS,
        config: DecisionEngineConfig = DecisionEngineConfig(),
        select_func: Callable[..., Dict[str, Any]] = select_best_model,
    ) -> None:
        self._config = config
        self._classifier = classifier
        self._registry_models = registry_models
        self._select_func = select_func

    @staticmethod
    def _has_strong_reasoning_signal(prompt: str) -> bool:
        prompt_lower = prompt.lower()
        return any(keyword in prompt_lower for keyword in REASONING_OVERRIDE_KEYWORDS)

    def _default_classifier(self, prompt: str) -> Dict[str, object]:
        return predict_prompt(
            prompt,
            model_dir=self._config.model_dir,
            max_length=self._config.max_length,
        )
    def decide(self, prompt: str) -> DecisionOutput:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")

        classifier_fn = self._classifier or self._default_classifier
        classification = classifier_fn(prompt)

        predicted_complexity = str(classification["label"]).strip().lower()
        classifier_confidence = float(classification.get("confidence", 0.0))
        override_applied = self._has_strong_reasoning_signal(prompt)

        if override_applied:
            selected_model = "expensive_model"
            model_details = dict(self._registry_models[selected_model])
        else:
            # Avoid passing `weights_by_complexity=None` because some transformers/
            # registry helpers treat that as an override (instead of "use default").
            if self._config.weights is not None:
                selection = self._select_func(
                    predicted_complexity,
                    models=self._registry_models,
                    weights=self._config.weights,
                )
            elif self._config.weights_by_complexity is not None:
                selection = self._select_func(
                    predicted_complexity,
                    models=self._registry_models,
                    weights_by_complexity=self._config.weights_by_complexity,
                )
            else:
                selection = self._select_func(
                    predicted_complexity, models=self._registry_models
                )

            selected_model = str(selection["model_name"])
            model_details = dict(selection.get("model", {}))

        cost_per_token = float(model_details.get("cost_per_token", 0.0))
        latency = float(model_details.get("latency", 0.0))

        estimated_tokens = _estimate_tokens(
            prompt, tokens_per_char=self._config.tokens_per_char
        )
        estimated_cost = estimated_tokens * cost_per_token
        try:
            llm_output = generate_response(prompt, selected_model)
            llm_response = llm_output
        except Exception as e:
            llm_response = f"LLM failed: {str(e)}"
        
        save_context({
            "prompt": prompt,
            "response": llm_output,
            "model": selected_model
        })
        return {
            "selected_model": selected_model,
            "predicted_complexity": predicted_complexity,
            "classifier_confidence": classifier_confidence,
            "estimated_cost": estimated_cost,
            "estimated_latency": latency,
            "model_details": model_details if self._config.include_model_details else {},
            "override_applied": override_applied,
            "llm_response": llm_response,
        }

def decide_model(
    prompt: str,
    config: DecisionEngineConfig = DecisionEngineConfig(),
) -> DecisionOutput:
    """Convenience wrapper for one-shot decision making."""
    engine = DecisionEngine(config=config)
    return engine.decide(prompt)

