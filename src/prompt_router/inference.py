from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer


DEFAULT_MODEL_DIR = Path("models") / "distilbert_prompt_router"


class PromptClassifier:
    """Fast inference wrapper around the trained prompt classifier."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        device: Optional[str] = None,
        max_length: int = 96,
    ) -> None:
        model_dir = Path(model_dir)
        if not model_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {model_dir}")

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self._device = torch.device(device)
        self._max_length = max_length

        # local_files_only=True keeps inference fast and avoids network calls.
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_dir, use_fast=True, local_files_only=True
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True
        )
        self._model.to(self._device)
        self._model.eval()

    @property
    def device(self) -> str:
        return str(self._device)

    @property
    def id2label(self) -> dict[int, str]:
        # transformers typically stores string keys in config; normalize to int.
        raw = getattr(self._model.config, "id2label", {}) or {}
        normalized: dict[int, str] = {}
        for k, v in raw.items():
            try:
                normalized[int(k)] = str(v)
            except Exception:
                continue
        return normalized

    @torch.no_grad()
    def predict(self, prompt: str) -> Tuple[str, float]:
        """Predict label for a single prompt.

        Returns: (label, confidence) where confidence is top-1 softmax probability.
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")

        inputs = self._tokenizer(
            prompt,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        outputs = self._model(**inputs)
        logits = outputs.logits  # shape: [1, num_labels]
        probs = F.softmax(logits, dim=-1).squeeze(0)  # shape: [num_labels]

        top_idx = int(torch.argmax(probs).item())
        label = self.id2label.get(top_idx, str(top_idx))
        confidence = float(probs[top_idx].item())
        return label, confidence


@lru_cache(maxsize=4)
def _get_classifier(
    model_dir: str,
    device: Optional[str],
    max_length: int,
) -> PromptClassifier:
    return PromptClassifier(model_dir=model_dir, device=device, max_length=max_length)


def predict_prompt(
    prompt: str,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    device: Optional[str] = None,
    max_length: int = 96,
) -> dict[str, object]:
    """Reusable inference function for real-time usage.

    Loads the model once and caches it in-process.
    """
    classifier = _get_classifier(str(Path(model_dir)), device, max_length)
    label, confidence = classifier.predict(prompt)
    return {
        "label": label,
        "confidence": confidence,
        "device": classifier.device,
    }

