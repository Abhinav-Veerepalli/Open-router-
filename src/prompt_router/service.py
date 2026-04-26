from __future__ import annotations

from fastapi import FastAPI, HTTPException

from .decision_engine import DecisionEngine, DecisionEngineConfig
from .feedback import FeedbackLogger
from .llm_gateway import generate_response
from .schemas import PromptRequest, PromptRoutingResponse
from .utils.logging import configure_logging, get_logger


configure_logging()
logger = get_logger(__name__)


def create_app() -> FastAPI:
    # Engine internally uses the trained transformer inference + model registry.
    engine = DecisionEngine(config=DecisionEngineConfig())
    feedback_logger = FeedbackLogger()

    app = FastAPI(
        title="OpenRouter Prompt Routing Service",
        version="0.2.0",
        description="API service for prompt complexity classification and LLM model selection.",
    )

    @app.get("/healthz")
    def health_check() -> dict:
        return {
            "status": "ok",
            "service": "open-router",
            "decision_engine": "ready",
        }

    @app.post("/route", response_model=PromptRoutingResponse)
    def route_prompt(request: PromptRequest) -> PromptRoutingResponse:
        try:
            decision = engine.decide(request.prompt)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Routing failed", exc_info=exc)
            raise HTTPException(status_code=500, detail="Routing failed") from exc

        try:
            llm_response = generate_response(
                prompt=request.prompt, selected_model=str(decision["selected_model"])
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("LLM generation failed", exc_info=exc)
            raise HTTPException(status_code=502, detail="LLM generation failed") from exc

        # Log routing feedback for offline analysis/tuning.
        try:
            feedback_logger.log(
                prompt=request.prompt,
                predicted_complexity=str(decision["predicted_complexity"]),
                selected_model=str(decision["selected_model"]),
                latency=float(decision["estimated_latency"]),
                cost=float(decision["estimated_cost"]),
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Failed to persist feedback log", exc_info=exc)

        return PromptRoutingResponse(
            prompt=request.prompt,
            selected_model=str(decision["selected_model"]),
            complexity=str(decision["predicted_complexity"]),
            cost_estimate=float(decision["estimated_cost"]),
            latency_estimate=float(decision["estimated_latency"]),
            confidence=float(decision["classifier_confidence"]),
            llm_response=llm_response,
        )

    return app


app = create_app()

