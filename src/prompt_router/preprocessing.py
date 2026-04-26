from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


REQUIRED_COLUMNS = ("prompt", "label")
DEFAULT_LABEL_ORDER = ("simple", "medium", "complex")


@dataclass(frozen=True)
class ProcessedDataset:
    """Container for processed train/validation data."""

    X_train: pd.Series
    X_val: pd.Series
    y_train: pd.Series
    y_val: pd.Series
    label_to_id: Dict[str, int]
    id_to_label: Dict[int, str]


def load_prompt_dataset(csv_path: str | Path = "data/prompts.csv") -> pd.DataFrame:
    """Load raw prompt dataset from CSV and validate expected schema."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    missing_columns = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset missing required columns: {missing_columns}")
    return df


def clean_prompt_text(text: str) -> str:
    """Normalize prompt text for downstream training."""
    return " ".join(str(text).strip().lower().split())


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean prompt text and label values."""
    cleaned = df.copy()
    cleaned["prompt"] = cleaned["prompt"].astype(str).map(clean_prompt_text)
    cleaned["label"] = cleaned["label"].astype(str).str.strip().str.lower()

    cleaned = cleaned.dropna(subset=["prompt", "label"])
    cleaned = cleaned[cleaned["prompt"] != ""]
    return cleaned


def build_label_encoder(
    labels: pd.Series, label_order: Tuple[str, ...] = DEFAULT_LABEL_ORDER
) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Create label-id mappings.

    Uses `label_order` first, then appends any extra labels found in data
    in sorted order to keep behavior deterministic.
    """
    observed = set(labels.astype(str).tolist())
    ordered_labels = [label for label in label_order if label in observed]
    extras = sorted(observed.difference(ordered_labels))
    final_order = ordered_labels + extras

    if not final_order:
        raise ValueError("No labels found to encode.")

    label_to_id = {label: idx for idx, label in enumerate(final_order)}
    id_to_label = {idx: label for label, idx in label_to_id.items()}
    return label_to_id, id_to_label


def encode_labels(df: pd.DataFrame, label_to_id: Dict[str, int]) -> pd.DataFrame:
    """Encode string labels into integer targets."""
    encoded = df.copy()
    encoded["label_id"] = encoded["label"].map(label_to_id)

    if encoded["label_id"].isna().any():
        unknown_labels = encoded.loc[encoded["label_id"].isna(), "label"].unique()
        raise ValueError(f"Found labels without encoding: {unknown_labels.tolist()}")

    encoded["label_id"] = encoded["label_id"].astype(int)
    return encoded


def split_train_validation(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Split processed dataset into train and validation subsets."""
    stratify_col = df["label_id"] if stratify else None

    X_train, X_val, y_train, y_val = train_test_split(
        df["prompt"],
        df["label_id"],
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_col,
    )
    return X_train.reset_index(drop=True), X_val.reset_index(drop=True), y_train.reset_index(
        drop=True
    ), y_val.reset_index(drop=True)


def preprocess_prompt_dataset(
    csv_path: str | Path = "data/prompts.csv",
    test_size: float = 0.2,
    random_state: int = 42,
) -> ProcessedDataset:
    """Full preprocessing pipeline for prompt classification training."""
    raw_df = load_prompt_dataset(csv_path)
    cleaned_df = clean_dataset(raw_df)

    label_to_id, id_to_label = build_label_encoder(cleaned_df["label"])
    encoded_df = encode_labels(cleaned_df, label_to_id)

    X_train, X_val, y_train, y_val = split_train_validation(
        encoded_df,
        test_size=test_size,
        random_state=random_state,
        stratify=True,
    )

    return ProcessedDataset(
        X_train=X_train,
        X_val=X_val,
        y_train=y_train,
        y_val=y_val,
        label_to_id=label_to_id,
        id_to_label=id_to_label,
    )

