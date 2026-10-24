import argparse
import json
import os
import sys
from numbers import Real
from pathlib import Path
from statistics import fmean, stdev
from typing import Any, Dict, Tuple

import torch
from transformers import PretrainedConfig, TrainingArguments

from train import _read_yaml_config, _select_fields
from training.collate import VSLNetCollator
from training.dataset import load_datasets
from training.model_config import ModelConfig, build_model
from training.trainer import SpanTrainer, TrainerConfig, build_compute_metrics
from training.utils import get_experiment_id

WANDB_PROJECT = "topic-localization"
os.environ["WANDB_PROJECT"] = WANDB_PROJECT
os.environ["WANDB_LOG_MODEL"] = "checkpoint"


def _load_config(model_dir: Path, config_file: str | None) -> Tuple[TrainerConfig, Dict[str, Any]]:
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config.json in model directory: {config_path}")

    with config_path.open("r", encoding="utf-8") as inp:
        config_json = json.load(inp)

    cfg_overrides: dict[str, Any] = {}
    model_overrides: dict[str, Any] = {}

    if config_file:
        cfg_path = Path(config_file)
        if not cfg_path.exists():
            raise FileNotFoundError(f"Config file not found: {cfg_path}")
        cfg_yaml = _read_yaml_config(cfg_path)

        if "trainer" in cfg_yaml or "model" in cfg_yaml:
            cfg_overrides = _select_fields(
                cfg_yaml.get("trainer", {}),
                TrainerConfig.__dataclass_fields__.keys(),
            )
            model_overrides = cfg_yaml.get("model", {}) or {}
        else:
            cfg_overrides = _select_fields(cfg_yaml, TrainerConfig.__dataclass_fields__.keys())

    merged_cfg = dict(config_json)
    merged_cfg.update(cfg_overrides)
    cfg = TrainerConfig(**merged_cfg)
    return cfg, model_overrides


def _load_model_metadata(model_dir: Path) -> Dict[str, Any]:
    metadata_path = model_dir / "model_config.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing model_config.json in model directory: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8") as inp:
        return json.load(inp)


def _build_model(
    cfg: TrainerConfig,
    model_metadata: Dict[str, Any],
    model_overrides: Dict[str, Any],
) -> Tuple[torch.nn.Module, str, int]:
    model_id = model_metadata.get("model_id", "vslnet-text")
    model_config = ModelConfig.from_dict(model_overrides, model_id=model_id)
    text_emb_model_config = PretrainedConfig.from_pretrained(cfg.embed_model_id)
    text_emb_dim = text_emb_model_config.hidden_size
    model, _ = build_model(model_config, text_emb_dim, model_metadata.get("model_kwargs"))
    return model, model_id, text_emb_dim


def _resolve_checkpoint_path(model_dir: Path) -> Path:
    candidate_paths = [
        model_dir / "pytorch_model.bin",
        model_dir / "model.safetensors",
    ]
    for candidate in candidate_paths:
        if candidate.is_file():
            return candidate

    checkpoint_dirs = sorted(
        (p for p in model_dir.glob("checkpoint-*") if p.is_dir() and p.name.split("-")[-1].isdigit()),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    if checkpoint_dirs:
        for checkpoint_dir in reversed(checkpoint_dirs):
            for candidate in (
                checkpoint_dir / "pytorch_model.bin",
                checkpoint_dir / "model.safetensors",
            ):
                if candidate.is_file():
                    return candidate

    raise FileNotFoundError(
        f"No checkpoint found in {model_dir}. Expected pytorch_model.bin or model.safetensors."
    )


def _load_model_weights(model: torch.nn.Module, checkpoint_path: Path) -> None:
    if checkpoint_path.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError(
                "safetensors is required to load .safetensors checkpoints."
            ) from exc
        state_dict = load_file(str(checkpoint_path))
    else:
        state_dict = torch.load(checkpoint_path, map_location="cpu")

    model.load_state_dict(state_dict)


def _create_evaluation_dir(model_dir: Path) -> Path:
    evaluation_dir = model_dir / "evaluations" / get_experiment_id(prefix="eval")
    evaluation_dir.mkdir(parents=True, exist_ok=False)
    return evaluation_dir


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as outp:
        json.dump(data, outp, indent=2)


def _resolve_audio_shuffle_seeds(
    cfg: TrainerConfig,
    requested_seeds: list[int] | None,
) -> list[int | None]:
    if requested_seeds is not None and not cfg.shuffle_audio_embeddings:
        raise ValueError("--audio-shuffle-seeds requires shuffle_audio_embeddings=true.")
    if requested_seeds is not None and len(requested_seeds) != len(set(requested_seeds)):
        raise ValueError("--audio-shuffle-seeds must not contain duplicate seeds.")
    if cfg.shuffle_audio_embeddings:
        return requested_seeds or [cfg.audio_shuffle_seed]
    return [None]


def _save_evaluation_config(
    evaluation_dir: Path,
    cfg: TrainerConfig,
    args: argparse.Namespace,
    model_metadata: Dict[str, Any],
    model_overrides: Dict[str, Any],
    checkpoint_path: Path,
    audio_shuffle_seeds: list[int | None],
) -> None:
    evaluation_config = {
        "trainer_config": cfg.__dict__,
        "model_config": model_metadata,
        "model_overrides": model_overrides,
        "evaluation": {
            "arguments": vars(args),
            "checkpoint_path": str(checkpoint_path.resolve()),
            "audio_shuffle_seeds": (
                audio_shuffle_seeds if cfg.shuffle_audio_embeddings else None
            ),
        },
    }
    _write_json(evaluation_dir / "evaluation_config.json", evaluation_config)


def _run_single_evaluation(
    trainer: SpanTrainer,
    eval_dataset,
    split: str,
    metrics_path: Path,
    audio_shuffle_seed: int | None = None,
) -> Dict[str, float]:
    if audio_shuffle_seed is not None:
        eval_dataset.set_audio_shuffle_seed(audio_shuffle_seed)
        print(f"[INFO] Evaluating with audio_shuffle_seed={audio_shuffle_seed}", flush=True)

    metrics = trainer.evaluate(eval_dataset, metric_key_prefix=split)
    _write_json(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def _aggregate_audio_shuffle_metrics(
    seeds: list[int],
    metrics_by_seed: list[Dict[str, float]],
) -> Dict[str, Any]:
    if len(seeds) != len(metrics_by_seed) or len(seeds) < 2:
        raise ValueError("Aggregation requires metrics for at least two audio-shuffle seeds.")

    excluded_suffixes = (
        "_runtime",
        "_samples_per_second",
        "_steps_per_second",
        "_samples",
        "_jit_compilation_time",
        "_model_preparation_time",
    )
    common_keys = set.intersection(*(set(metrics) for metrics in metrics_by_seed))
    aggregated_metrics: Dict[str, Dict[str, float]] = {}

    for key in sorted(common_keys):
        values = [metrics[key] for metrics in metrics_by_seed]
        if key == "epoch" or key.endswith("_epoch") or key.endswith(excluded_suffixes):
            continue
        if not all(isinstance(value, Real) and not isinstance(value, bool) for value in values):
            continue
        float_values = [float(value) for value in values]
        aggregated_metrics[key] = {
            "mean": fmean(float_values),
            "std": stdev(float_values),
        }

    return {
        "audio_shuffle_seeds": seeds,
        "metrics": aggregated_metrics,
    }


def main() -> None:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    parser = argparse.ArgumentParser(description="Evaluate a trained model checkpoint.")
    parser.add_argument("--model-dir", type=str, required=True, help="Model directory containing config.json, model_config.json, and weights.")
    parser.add_argument(
        "--config-file",
        type=str,
        default=None,
        help="Path to YAML config file (optional overrides).",
    )
    parser.add_argument("--split", type=str, default="test", help="Dataset split to evaluate.")
    parser.add_argument("--perturb", type=str, default=None, help="Optional perturbation to apply to the dataset (e.g., 'typo').")
    parser.add_argument(
        "--audio-shuffle-seeds",
        type=int,
        nargs="+",
        default=None,
        help="Fixed audio-shuffle seeds to evaluate (requires shuffled audio embeddings).",
    )
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    if not model_dir.is_dir():
        print(f"ERROR: Model directory not found: {model_dir}", flush=True)
        sys.exit(1)

    if args.split not in {"train", "dev", "test"}:
        print("ERROR: --split must be one of train, dev, or test.", flush=True)
        sys.exit(1)

    cfg, model_overrides = _load_config(model_dir, args.config_file)
    try:
        audio_shuffle_seeds = _resolve_audio_shuffle_seeds(cfg, args.audio_shuffle_seeds)
    except ValueError as exc:
        parser.error(str(exc))

    model_metadata = _load_model_metadata(model_dir)
    model, model_id, text_emb_dim = _build_model(cfg, model_metadata, model_overrides)
    checkpoint_path = _resolve_checkpoint_path(model_dir)
    _load_model_weights(model, checkpoint_path)

    load_audio_encodings = model_metadata.get("load_audio_encodings", model_id.endswith(("-multi", "-audio")))
    eval_splits = {args.split: cfg.splits.get(args.split, [])}
    if args.perturb is not None:
        print("### Using the following query perturbation:", args.perturb, flush=True)
    train_ds, dev_ds, test_ds = load_datasets(
        datasets=cfg.datasets,
        splits=eval_splits,
        embed_model_id=cfg.embed_model_id,
        load_encoder_states=load_audio_encodings,
        enc_layer_id=cfg.enc_layer_id,
        enc_variant=cfg.enc_variant,
        encodings_dirname=cfg.encodings_dirname,
        title_token_embeddings=cfg.title_token_embeddings,
        num_train_recordings=cfg.num_train_recordings,
        num_dev_recordings=cfg.num_dev_recordings,
        num_test_recordings=cfg.num_test_recordings,
        sent_emb_cache=cfg.sent_emb_cache,
        perturb=args.perturb,
        shuffle_audio_embeddings=cfg.shuffle_audio_embeddings,
        shuffle_seed=cfg.audio_shuffle_seed,
    )

    split_to_dataset = {
        "train": train_ds,
        "dev": dev_ds,
        "test": test_ds,
    }
    eval_dataset = split_to_dataset[args.split]
    if len(eval_dataset) == 0:
        parser.error(f"No samples found for split '{args.split}'. Check the split configuration and input files.")

    data_collator = VSLNetCollator(feature_dtype=torch.bfloat16 if cfg.bf16 else torch.float32)
    compute_metrics = build_compute_metrics(cfg.iou_thresholds, cfg.max_span)
    evaluation_dir = _create_evaluation_dir(model_dir)
    _save_evaluation_config(
        evaluation_dir=evaluation_dir,
        cfg=cfg,
        args=args,
        model_metadata=model_metadata,
        model_overrides=model_overrides,
        checkpoint_path=checkpoint_path,
        audio_shuffle_seeds=audio_shuffle_seeds,
    )

    eval_args = TrainingArguments(
        output_dir=str(evaluation_dir),
        per_device_eval_batch_size=cfg.batch_size,
        dataloader_num_workers=cfg.dataloader_num_workers,
        fp16=cfg.fp16,
        bf16=cfg.bf16,
        logging_steps=cfg.logging_steps,
        report_to=cfg.report_to,
    )

    trainer = SpanTrainer(
        model=model,
        args=eval_args,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        label_names=list(cfg.label_names),
    )

    print(
        f"[INFO] Evaluating split={args.split} with model_id={model_id} in {model_dir}",
        flush=True,
    )
    print(f"[INFO] Model dims: input_dim={text_emb_dim}, query_dim={text_emb_dim}", flush=True)
    print(f"[INFO] Saving evaluation outputs to {evaluation_dir}", flush=True)

    metrics_by_seed = []
    for audio_shuffle_seed in audio_shuffle_seeds:
        if audio_shuffle_seed is None:
            metrics_path = evaluation_dir / "metrics.json"
        else:
            metrics_path = evaluation_dir / f"audio_shuffle_seed_{audio_shuffle_seed}_metrics.json"
        metrics = _run_single_evaluation(
            trainer=trainer,
            eval_dataset=eval_dataset,
            split=args.split,
            metrics_path=metrics_path,
            audio_shuffle_seed=audio_shuffle_seed,
        )
        metrics_by_seed.append(metrics)

    if cfg.shuffle_audio_embeddings and len(audio_shuffle_seeds) > 1:
        aggregated_metrics = _aggregate_audio_shuffle_metrics(
            seeds=[seed for seed in audio_shuffle_seeds if seed is not None],
            metrics_by_seed=metrics_by_seed,
        )
        aggregated_metrics_path = evaluation_dir / "audio_shuffle_aggregated_metrics.json"
        _write_json(aggregated_metrics_path, aggregated_metrics)
        print(f"[INFO] Saved aggregated metrics to {aggregated_metrics_path}", flush=True)
        print(json.dumps(aggregated_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
