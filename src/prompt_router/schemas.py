from __future__ import annotations

from pydantic import BaseModel, Field


class PromptRequest(BaseModel):
    """Request payload for model routing."""

    prompt: str = Field(..., min_length=1)


class PromptRoutingResponse(BaseModel):
    """Response payload for Open Router decision output."""

    prompt: str
    selected_model: str
    complexity: str
    cost_estimate: float = Field(..., ge=0.0)
    latency_estimate: float = Field(..., ge=0.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    llm_response: str

