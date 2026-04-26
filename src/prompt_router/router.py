from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .config import get_settings
from .schemas import PromptRequest, RouteCandidate
from .utils.logging import get_logger


logger = get_logger(__name__)
settings = get_settings()


@dataclass
class RoutingArtifacts:
    vectorizer: TfidfVectorizer
    classifier: LogisticRegression
    classes_: np.ndarray
    version: str = "0.1.0"


class PromptRouter:
    """Production-ready routing interface.

    This class abstracts away the underlying model so the API layer can
    remain stable even if you later swap out the implementation
    (e.g. use transformers instead of TF-IDF + logistic regression).
    """

    def __init__(self, artifacts: RoutingArtifacts | None = None) -> None:
        self._artifacts = artifacts

    @property
    def model_version(self) -> str:
        if self._artifacts is None:
            return "fallback-0.1.0"
        return self._artifacts.version

    def is_trained(self) -> bool:
        return self._artifacts is not None

    def route(self, request: PromptRequest) -> List[RouteCandidate]:
        if self._artifacts is None:
            logger.debug("Using keyword fallback routing")
            return self._keyword_fallback(request)
        return self._predict_with_model(request)

    def _predict_with_model(self, request: PromptRequest) -> List[RouteCandidate]:
        assert self._artifacts is not None  # for type checkers

        x = self._artifacts.vectorizer.transform([request.prompt])
        proba = self._artifacts.classifier.predict_proba(x)[0]
        classes = self._artifacts.classes_

        indices = np.argsort(proba)[::-1][: request.top_k]
        candidates = [
            RouteCandidate(route_id=str(classes[i]), confidence=float(proba[i]))
            for i in indices
        ]

        logger.debug(
            "Predicted routes",
            extra={"prompt": request.prompt, "routes": [c.route_id for c in candidates]},
        )
        return candidates

    def _keyword_fallback(self, request: PromptRequest) -> List[RouteCandidate]:
        prompt_lower = request.prompt.lower()
        scores: dict[str, float] = {}

        for route_id, keywords in settings.fallback_keywords.items():
            score = float(sum(1 for kw in keywords if kw in prompt_lower))
            if score > 0:
                scores[route_id] = score

        if not scores:
            scores = {"general": 1.0}

        total = sum(scores.values())
        normalized = {k: v / total for k, v in scores.items()}

        sorted_items = sorted(
            normalized.items(), key=lambda kv: kv[1], reverse=True
        )[: request.top_k]

        return [
            RouteCandidate(route_id=route_id, confidence=confidence)
            for route_id, confidence in sorted_items
        ]


def train_router(
    prompts: Sequence[str],
    route_ids: Sequence[str],
    max_features: int = 10000,
    C: float = 2.0,
) -> RoutingArtifacts:
    """Train a simple TF-IDF + logistic regression router.

    This is intentionally lightweight and easy to productionize.
    """
    if len(prompts) != len(route_ids):
        raise ValueError("prompts and route_ids must have the same length")

    logger.info("Training routing model", extra={"num_samples": len(prompts)})

    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    X = vectorizer.fit_transform(prompts)

    classifier = LogisticRegression(
        C=C, max_iter=1000, n_jobs=-1, multi_class="auto"
    )
    classifier.fit(X, route_ids)

    artifacts = RoutingArtifacts(
        vectorizer=vectorizer,
        classifier=classifier,
        classes_=classifier.classes_,
        version="router-tfidf-logreg-0.1.0",
    )

    logger.info("Finished training routing model")
    return artifacts

