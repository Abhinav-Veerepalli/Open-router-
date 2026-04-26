from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, TypedDict

import pandas as pd


class FeedbackRow(TypedDict):
    timestamp_utc: str
    prompt: str
    predicted_complexity: str
    selected_model: str
    latency: float
    cost: float


DEFAULT_FEEDBACK_LOG_PATH = Path("data") / "router_feedback_logs.csv"
_REQUIRED_COLUMNS = [
    "timestamp_utc",
    "prompt",
    "predicted_complexity",
    "selected_model",
    "latency",
    "cost",
]


@dataclass
class FeedbackLogger:
    """CSV-based feedback logger for router decisions."""

    log_path: Path = DEFAULT_FEEDBACK_LOG_PATH

    def __post_init__(self) -> None:
        self.log_path = Path(self.log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.log_path.exists():
            pd.DataFrame(columns=_REQUIRED_COLUMNS).to_csv(self.log_path, index=False)

    def log(
        self,
        *,
        prompt: str,
        predicted_complexity: str,
        selected_model: str,
        latency: float,
        cost: float,
    ) -> None:
        row: FeedbackRow = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "prompt": prompt,
            "predicted_complexity": str(predicted_complexity).strip().lower(),
            "selected_model": str(selected_model),
            "latency": float(latency),
            "cost": float(cost),
        }

        df = pd.DataFrame([row], columns=_REQUIRED_COLUMNS)
        # append mode keeps writes lightweight for real-time API usage
        df.to_csv(self.log_path, mode="a", header=False, index=False)


def analyze_feedback_logs(
    log_path: str | Path = DEFAULT_FEEDBACK_LOG_PATH,
) -> Dict[str, Dict[str, float]]:
    """Suggest updated routing weights from historical feedback logs.

    Strategy:
    - Aggregate average cost + latency by complexity class.
    - If complexity has high normalized operational overhead, increase cost/latency
      influence slightly; otherwise keep stronger quality preference.

    Returns weights compatible with `select_best_model(..., weights_by_complexity=...)`.
    """
    path = Path(log_path)
    if not path.exists():
        return {
            "simple": {"quality": 0.20, "cost": 0.60, "latency": 0.20},
            "medium": {"quality": 0.40, "cost": 0.40, "latency": 0.20},
            "complex": {"quality": 0.70, "cost": 0.20, "latency": 0.10},
        }

    df = pd.read_csv(path)
    if df.empty:
        return {
            "simple": {"quality": 0.20, "cost": 0.60, "latency": 0.20},
            "medium": {"quality": 0.40, "cost": 0.40, "latency": 0.20},
            "complex": {"quality": 0.70, "cost": 0.20, "latency": 0.10},
        }

    for col in ["predicted_complexity", "latency", "cost"]:
        if col not in df.columns:
            raise ValueError(f"Missing required column in feedback logs: {col}")

    base = {
        "simple": {"quality": 0.20, "cost": 0.60, "latency": 0.20},
        "medium": {"quality": 0.40, "cost": 0.40, "latency": 0.20},
        "complex": {"quality": 0.70, "cost": 0.20, "latency": 0.10},
    }

    grouped = (
        df.groupby("predicted_complexity", dropna=True)[["latency", "cost"]]
        .mean()
        .reset_index()
    )
    if grouped.empty:
        return base

    # normalize per metric to [0,1] across available complexities
    lat_min, lat_max = grouped["latency"].min(), grouped["latency"].max()
    cost_min, cost_max = grouped["cost"].min(), grouped["cost"].max()

    def _norm(v: float, vmin: float, vmax: float) -> float:
        if vmax <= vmin:
            return 0.0
        return float((v - vmin) / (vmax - vmin))

    updated: Dict[str, Dict[str, float]] = {k: dict(v) for k, v in base.items()}

    for _, row in grouped.iterrows():
        complexity = str(row["predicted_complexity"]).strip().lower()
        if complexity not in updated:
            continue

        pressure = 0.5 * _norm(float(row["latency"]), lat_min, lat_max) + 0.5 * _norm(
            float(row["cost"]), cost_min, cost_max
        )

        # shift up to 20% weight from quality to efficiency (cost+latency)
        shift = 0.20 * pressure
        quality = max(0.05, updated[complexity]["quality"] - shift)
        remaining = 1.0 - quality
        cost_share = updated[complexity]["cost"] / (
            updated[complexity]["cost"] + updated[complexity]["latency"]
        )
        latency_share = 1.0 - cost_share
        updated[complexity]["quality"] = quality
        updated[complexity]["cost"] = remaining * cost_share
        updated[complexity]["latency"] = remaining * latency_share

    return updated

