from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from .preprocessing import preprocess_prompt_dataset
from .utils.logging import get_logger


logger = get_logger(__name__)


@dataclass(frozen=True)
class TransformerTrainingConfig:
    data_path: str = "data/prompts.csv"
    model_name: str = "distilbert-base-uncased"
    output_dir: str = "models/distilbert_prompt_router"
    max_length: int = 96
    train_batch_size: int = 16
    eval_batch_size: int = 32
    learning_rate: float = 5e-5
    num_train_epochs: float = 2.0
    weight_decay: float = 0.01
    random_state: int = 42
    test_size: float = 0.2


def _build_hf_datasets(
    config: TransformerTrainingConfig,
) -> tuple[Dataset, Dataset, dict[str, int], dict[int, str]]:
    processed = preprocess_prompt_dataset(
        csv_path=config.data_path,
        test_size=config.test_size,
        random_state=config.random_state,
    )

    train_df = processed.X_train.to_frame(name="prompt")
    train_df["labels"] = processed.y_train
    val_df = processed.X_val.to_frame(name="prompt")
    val_df["labels"] = processed.y_val

    train_dataset = Dataset.from_pandas(train_df, preserve_index=False)
    val_dataset = Dataset.from_pandas(val_df, preserve_index=False)
    return train_dataset, val_dataset, processed.label_to_id, processed.id_to_label


def _tokenize_datasets(
    train_dataset: Dataset,
    val_dataset: Dataset,
    tokenizer: AutoTokenizer,
    max_length: int,
) -> tuple[Dataset, Dataset]:
    def tokenize_batch(batch: Dict[str, list[str]]) -> Dict[str, Any]:
        return tokenizer(
            batch["prompt"],
            truncation=True,
            max_length=max_length,
        )

    tokenized_train = train_dataset.map(tokenize_batch, batched=True)
    tokenized_val = val_dataset.map(tokenize_batch, batched=True)
    return tokenized_train, tokenized_val


def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "f1_weighted": f1_score(labels, preds, average="weighted"),
    }


def train_prompt_classifier(config: TransformerTrainingConfig) -> Dict[str, float]:
    output_path = Path(config.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info("Preparing datasets")
    train_dataset, val_dataset, label_to_id, id_to_label = _build_hf_datasets(config)

    logger.info("Loading tokenizer and model", extra={"model_name": config.model_name})
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=len(label_to_id),
        label2id=label_to_id,
        id2label=id_to_label,
    )

    tokenized_train, tokenized_val = _tokenize_datasets(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        tokenizer=tokenizer,
        max_length=config.max_length,
    )

    training_args = TrainingArguments(
        output_dir=config.output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=20,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        num_train_epochs=config.num_train_epochs,
        weight_decay=config.weight_decay,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        report_to="none",
        seed=config.random_state,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    logger.info("Starting training")
    trainer.train()

    logger.info("Running final evaluation")
    metrics = trainer.evaluate()

    logger.info("Saving model and tokenizer", extra={"output_dir": str(output_path)})
    trainer.save_model(str(output_path))
    tokenizer.save_pretrained(str(output_path))

    metadata = {
        "config": asdict(config),
        "label_to_id": label_to_id,
        "id_to_label": {str(k): v for k, v in id_to_label.items()},
        "metrics": metrics,
    }
    metadata_path = output_path / "training_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    logger.info("Training complete", extra={"metrics": metrics})
    return metrics


def main() -> None:
    config = TransformerTrainingConfig()
    try:
        metrics = train_prompt_classifier(config)
        print("Training complete.")
        print(json.dumps(metrics, indent=2))
    except ImportError as exc:
        raise RuntimeError(
            "Training requires a PyTorch-backed transformers setup. "
            "Install torch in your environment and retry."
        ) from exc


if __name__ == "__main__":
    main()

