from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union, Any
import os
import json

import numpy as np
import torch
from torch import nn
import wandb

from transformers import (
    Trainer,
    TrainerCallback,
    TrainingArguments,
    EarlyStoppingCallback,
    EvalPrediction,
    set_seed,
)

from .collate import VSLNetCollator
from .decode import decode_best_spans
from .dataset import load_datasets
from .utils import get_experiment_id, count_and_print_parameters


@dataclass
class TrainerConfig:
    # Data I/O
    datasets: Dict[str, Dict[str, Any]] = field(
        default_factory=lambda: {
            "euronews": {
                "base_dir": "SpeechTopSeg/additional_experiments/data",
                "asr_dir": "data/out_transcription",
                "layout": "euronews",
                "languages": ["en"],
            }
        }
    )
    splits: Dict[str, List[str]] = field(
        default_factory=lambda: {
            "train": ["euronews:en"],
            "dev": ["euronews:en"],
            "test": ["euronews:en"],
        }
    )
    embed_model_id: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    title_token_embeddings: bool = True  # Use token-level title embeddings (True) or pooled (False)
    enc_layer_id: int = 32  # Use the audio enc states from this layer (only used for audio-augmented models)
    enc_variant: str = "sent_ext_mean"
    encodings_dirname: str = "encodings"
    num_train_recordings: Optional[int] = None
    num_dev_recordings: Optional[int] = None
    num_test_recordings: Optional[int] = None
    load_encoder_states: bool = False  # Load pre-computed ASR encoder states
    output_dir: str = "train_output"
    overwrite_output_dir: bool = True
    sent_emb_cache: Optional[str] = None
    shuffle_audio_embeddings: bool = False
    audio_shuffle_seed: int = 0

    # Core training
    num_train_epochs: float = 20.0
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    batch_size: int = 32
    gradient_accumulation_steps: int = 1
    warmup_ratio: float = 0.05
    lr_scheduler_type: str = "cosine"  # any valid transformers SchedulerType string

    # Mixed precision
    fp16: bool = False
    bf16: bool = True
    dataloader_num_workers: int = 4

    # Logging / eval / save
    logging_steps: int = 50
    eval_strategy: str = "epoch"   # "no" | "steps" | "epoch"
    eval_steps: int = 500
    save_strategy: str = "epoch"
    save_steps: int = 500
    save_total_limit: int = 2
    early_stopping_patience: int = 2
    early_stopping_threshold: float = 0.0
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_r1_iou_0_5"
    greater_is_better: bool = True
    report_to: Union[str, List[str]] = field(default_factory=lambda: ["wandb"])

    seed: int = 0
    label_names: Tuple[str, str] = ("start_position", "end_position")

    # Decoding/metrics
    iou_thresholds: Tuple[float, ...] = (0.3, 0.5, 0.7)
    max_span: Optional[int] = None  # optional constraint on (end-start+1)

    def __post_init__(self) -> None:
        """Validate dataset/split configuration early to fail fast on invalid IDs or layouts."""
        def _parse_dataset_id(dataset_id: str) -> tuple[str, Optional[str]]:
            if ":" in dataset_id:
                name, language = dataset_id.split(":", 1)
                name = name.strip()
                language = language.strip()
                if not name or not language:
                    raise ValueError(f"Invalid dataset id '{dataset_id}'. Expected 'name' or 'name:lang'.")
                return name, language
            dataset_id = dataset_id.strip()
            if not dataset_id:
                raise ValueError("Dataset id cannot be empty.")
            return dataset_id, None

        valid_layouts = {"euronews", "flat"}
        for dataset_name, dataset_cfg in (self.datasets or {}).items():
            if "base_dir" not in dataset_cfg or "asr_dir" not in dataset_cfg:
                raise ValueError(
                    f"Dataset '{dataset_name}' must define 'base_dir' and 'asr_dir' in TrainerConfig.datasets."
                )
            layout = str(dataset_cfg.get("layout", "")).lower()
            if layout not in valid_layouts:
                raise ValueError(
                    f"Dataset '{dataset_name}' has invalid layout '{dataset_cfg.get('layout')}'. "
                    f"Expected one of {sorted(valid_layouts)}."
                )
            if layout == "euronews" and "languages" in dataset_cfg:
                languages = dataset_cfg.get("languages")
                if not isinstance(languages, list) or not all(isinstance(x, str) for x in languages):
                    raise ValueError(
                        f"Dataset '{dataset_name}' languages must be a list of strings when provided."
                    )

        for split_name, split_ids in (self.splits or {}).items():
            for dataset_id in split_ids:
                dataset_name, language = _parse_dataset_id(dataset_id)
                if dataset_name not in self.datasets:
                    raise ValueError(
                        f"Split '{split_name}' references unknown dataset '{dataset_name}'. "
                        f"Known datasets: {sorted(self.datasets.keys())}"
                    )
                dataset_cfg = self.datasets[dataset_name]
                layout = str(dataset_cfg.get("layout", "")).lower()
                if layout == "euronews":
                    if language is None:
                        raise ValueError(
                            f"Split '{split_name}' entry '{dataset_id}' must include a language for euronews layout."
                        )
                    languages = dataset_cfg.get("languages")
                    if languages and language not in languages:
                        raise ValueError(
                            f"Split '{split_name}' entry '{dataset_id}' uses language '{language}' not declared "
                            f"in datasets['{dataset_name}'].languages."
                        )
                elif layout == "flat" and language is not None:
                    raise ValueError(
                        f"Split '{split_name}' entry '{dataset_id}' should not include a language for flat layout."
                    )



# --------------------------
# Metrics helpers
# --------------------------
def span_iou(pred: Tuple[int, int], gold: Tuple[int, int]) -> float:
    """IoU over closed integer spans [s,e] in sentence index space."""
    ps, pe = int(pred[0]), int(pred[1])
    gs, ge = int(gold[0]), int(gold[1])
    if pe < ps or ge < gs:
        return 0.0
    inter = max(0, min(pe, ge) - max(ps, gs) + 1)
    if inter == 0:
        return 0.0
    union = (pe - ps + 1) + (ge - gs + 1) - inter
    return float(inter) / float(max(union, 1))


def _ensure_np_tuple(x) -> Tuple[np.ndarray, ...]:
    """Normalize predictions/labels into tuple[np.ndarray, ...]."""
    if isinstance(x, (list, tuple)):
        return tuple(np.asarray(xx) for xx in x)
    # EvalPrediction.label_ids can be a single np.ndarray
    return (np.asarray(x),)


def build_compute_metrics(
    iou_thresholds: Iterable[float] = (0.3, 0.5, 0.7),
    max_span: Optional[int] = None,
) -> Callable[[EvalPrediction], Dict[str, float]]:
    """
    Returns a compute_metrics function for HF Trainer.

    We expect predictions to be a tuple:
        (start_logits, end_logits, attention_mask)
    where each is (N, T). Labels come as tuple:
        (start_position, end_position) with shape (N,).

    Decoding uses decode_best_spans(start_logits, end_logits, attention_mask, max_span).
    """
    iou_thresholds = tuple(iou_thresholds)

    def compute_metrics(eval_pred: EvalPrediction) -> Dict[str, float]:
        preds = _ensure_np_tuple(eval_pred.predictions)
        labels = _ensure_np_tuple(eval_pred.label_ids)

        # unpack predictions
        if len(preds) == 3:
            start_logits, end_logits, attn_mask = preds
        elif len(preds) == 2:
            start_logits, end_logits = preds
            attn_mask = np.ones_like(start_logits, dtype=np.int64)
        else:
            raise ValueError(
                f"Expected predictions to have 2 or 3 arrays (start_logits, end_logits[, attention_mask]); got {len(preds)}"
            )

        # unpack labels
        if len(labels) == 2:
            gold_start, gold_end = labels
        elif len(labels) == 1 and labels[0].ndim == 2 and labels[0].shape[1] == 2:
            gold_start, gold_end = labels[0][:, 0], labels[0][:, 1]
        else:
            raise ValueError("Label ids must provide start and end positions.")

        # convert to torch for decoding helper
        sl = torch.from_numpy(start_logits)
        el = torch.from_numpy(end_logits)
        am = torch.from_numpy(attn_mask).long()

        pred_s, pred_e, _ = decode_best_spans(sl, el, attention_mask=am, max_span=max_span)
        pred_s = pred_s.cpu().numpy()
        pred_e = pred_e.cpu().numpy()

        # metrics
        N = pred_s.shape[0]
        ious = []
        exact = 0
        gold_len = []
        pred_len = []

        for i in range(N):
            iou = span_iou((int(pred_s[i]), int(pred_e[i])), (int(gold_start[i]), int(gold_end[i])))
            ious.append(iou)
            exact += int(iou == 1.0)
            gold_len.append(int(gold_end[i]) - int(gold_start[i]) + 1)
            pred_len.append(int(pred_e[i]) - int(pred_s[i]) + 1)

        metrics: Dict[str, float] = {
            "mean_iou": float(np.mean(ious)) if ious else 0.0,
            "em": float(exact) / float(N) if N else 0.0,
            "mean_gold_len": float(np.mean(gold_len)) if gold_len else 0.0,
            "mean_pred_len": float(np.mean(pred_len)) if pred_len else 0.0,
        }
        # Recall@1 at IoU thresholds == fraction of examples with IoU >= τ
        for t in iou_thresholds:
            key = f"r1_iou_{str(t).replace('.', '_')}"
            metrics[key] = float(np.mean([1.0 if i >= t else 0.0 for i in ious])) if ious else 0.0

        return metrics

    return compute_metrics


class SpanTrainer(Trainer):
    """
    Wrapper around HF trainer which:
      - passes custom label names
      - returns (start_logits, end_logits, attention_mask) as predictions
    """

    def __init__(self, *args, label_names: Optional[List[str]] = None, **kwargs):
        super().__init__(*args, **kwargs)
        # Ensure our label names are set (falls back to kwargs["label_names"] or TrainingArguments default)
        if label_names is not None:
            self.label_names = label_names
        elif not getattr(self, "label_names", None):
            self.label_names = ["start_position", "end_position"]

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        model.eval()
        with torch.no_grad():
            outputs = model(**inputs)  # labels stay inside inputs
            loss = outputs.get("loss", None)

        if prediction_loss_only:
            return loss, None, None

        start_logits = outputs["start_logits"].detach()
        end_logits   = outputs["end_logits"].detach()
        attn_mask = inputs.get("attention_mask", torch.ones_like(start_logits, dtype=torch.long))

        preds = (start_logits, end_logits, attn_mask)

        has_labels = all(k in inputs for k in self.label_names)
        label_ids = (inputs[self.label_names[0]], inputs[self.label_names[1]]) if has_labels else None

        return loss, preds, label_ids


class AudioShuffleEpochCallback(TrainerCallback):
    def __init__(self, train_dataset):
        self.train_dataset = train_dataset

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.train_dataset.set_epoch(int(state.epoch or 0))


def make_training_arguments(cfg: TrainerConfig, experiment_id: str) -> TrainingArguments:
    """
    Build HF TrainingArguments from our dataclass.
    """
    output_dir = os.path.join(cfg.output_dir, experiment_id)
    return TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=cfg.overwrite_output_dir,
        num_train_epochs=cfg.num_train_epochs,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type=cfg.lr_scheduler_type,
        fp16=cfg.fp16,
        bf16=cfg.bf16,
        dataloader_num_workers=cfg.dataloader_num_workers,
        logging_steps=cfg.logging_steps,
        eval_strategy=cfg.eval_strategy,
        eval_steps=cfg.eval_steps,
        save_strategy=cfg.save_strategy,
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        load_best_model_at_end=cfg.load_best_model_at_end,
        metric_for_best_model=cfg.metric_for_best_model,
        greater_is_better=cfg.greater_is_better,
        report_to=cfg.report_to,
        run_name=experiment_id,
        optim="adamw_torch",
    )


def run_training(
    cfg: TrainerConfig,
    model: nn.Module,
    data_collator: Optional[VSLNetCollator] = None,
    compute_metrics: Optional[Callable[[EvalPrediction], Dict[str, float]]] = None,
    load_audio_encodings: bool = False,
    tokenizer=None,
):
    """End-to-end training + dev + (optional) test evaluation."""
    set_seed(cfg.seed)
    train_ds, eval_ds, test_ds = load_datasets(
        datasets=cfg.datasets, splits=cfg.splits, embed_model_id=cfg.embed_model_id,
        load_encoder_states=load_audio_encodings, enc_layer_id=cfg.enc_layer_id, enc_variant=cfg.enc_variant,
        encodings_dirname=cfg.encodings_dirname,
        title_token_embeddings=cfg.title_token_embeddings, num_train_recordings=cfg.num_train_recordings,
        num_dev_recordings=cfg.num_dev_recordings, num_test_recordings=cfg.num_test_recordings,
        sent_emb_cache=cfg.sent_emb_cache,
        shuffle_audio_embeddings=cfg.shuffle_audio_embeddings,
        shuffle_seed=cfg.audio_shuffle_seed,
    )
    
    experiment_id = get_experiment_id()

    args = make_training_arguments(cfg, experiment_id)
    if compute_metrics is None:
        compute_metrics = build_compute_metrics(cfg.iou_thresholds, cfg.max_span)
    if data_collator is None:
        data_collator = VSLNetCollator(feature_dtype=torch.bfloat16 if cfg.bf16 else torch.float32)

    callbacks = [
        EarlyStoppingCallback(
            early_stopping_patience=cfg.early_stopping_patience,
            early_stopping_threshold=cfg.early_stopping_threshold,
        )
    ]
    if cfg.shuffle_audio_embeddings:
        callbacks.append(AudioShuffleEpochCallback(train_ds))

    trainer = SpanTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        label_names=list(cfg.label_names),
        callbacks=callbacks,
    )
    
    count_and_print_parameters(model)
    
    # if wandb_key:
    #     wandb.login(key=wandb_key)
    #     run = wandb.init()
    train_result = trainer.train()
    trainer.save_model()

    metrics = trainer.evaluate()  # dev metrics
    metrics["train_samples"] = len(train_ds)
    metrics["eval_samples"] = len(eval_ds)
    trainer.log_metrics("eval", metrics)
    trainer.save_metrics("eval", metrics)
    trainer.save_state()

    if test_ds is not None and len(test_ds) > 0:
        test_metrics = trainer.evaluate(test_ds, metric_key_prefix="test")
        test_metrics["test_samples"] = len(test_ds)
        trainer.log_metrics(split="test", metrics=test_metrics)
        trainer.save_metrics(split="test", metrics=test_metrics)
    else:
        test_metrics = None
    
    # save config as json
    cfg_out = os.path.join(args.output_dir, "config.json")
    with open(cfg_out, "w", encoding="utf-8") as outp:
        json.dump(cfg.__dict__, outp, indent=2)
    
    return trainer, test_metrics
