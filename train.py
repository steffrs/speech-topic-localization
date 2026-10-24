# train.py
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any
import os
import yaml
import time

import torch
from transformers import PretrainedConfig

from training.trainer import (
    TrainerConfig,
    run_training,
    build_compute_metrics,
)
from training.collate import VSLNetCollator
from training.model_config import ModelConfig, build_model

WANDB_PROJECT = "topic-localization"
os.environ["WANDB_PROJECT"] = WANDB_PROJECT
os.environ["WANDB_LOG_MODEL"] = "checkpoint"


def _read_yaml_config(path: Path) -> Dict[str, Any]:
    with path.open("r") as f:
        data = yaml.safe_load(f)
    return data or {}


def _select_fields(src: Dict[str, Any], valid_keys) -> Dict[str, Any]:
    """Filter a dict to only keys present in valid_keys."""
    selected = dict()
    for k, v in (src or {}).items():
        if k in valid_keys:
            selected[k] = v
        else:
            print(f"[WARNING] Ignoring unknown training key '{k}'.", flush=True)
    return selected


def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    parser = argparse.ArgumentParser(description="Train VSLNet-style sentence span detector")
    parser.add_argument("-c", "--config-file", type=str, default=None,
                        help="Path to YAML config file (optional).")
    args = parser.parse_args()

    start_time = time.time()

    cfg_overrides: dict[str, Any] = {}
    model_overrides: dict[str, Any] = {}

    if args.config_file:
        cfg_path = Path(args.config_file)
        if not cfg_path.exists():
            print(f"ERROR: Config file not found: {cfg_path}", flush=True)
            sys.exit(1)
        cfg_yaml = _read_yaml_config(cfg_path)

        # Allow either flat keys or nested sections: {"trainer": {...}, "model": {...}}
        if "trainer" in cfg_yaml or "model" in cfg_yaml:
            cfg_overrides = _select_fields(cfg_yaml.get("trainer", {}), TrainerConfig.__dataclass_fields__.keys())
            model_overrides = cfg_yaml.get("model", {}) or {}
        else:
            cfg_overrides = _select_fields(cfg_yaml, TrainerConfig.__dataclass_fields__.keys())

    # Instantiate TrainerConfig (defaults overridden by YAML if provided)
    cfg = TrainerConfig(**cfg_overrides)

    model_config = ModelConfig.from_dict(model_overrides)
    model_id = model_config.id
    text_emb_model_config = PretrainedConfig.from_pretrained(cfg.embed_model_id)
    text_emb_dim = text_emb_model_config.hidden_size
    model, model_kwargs = build_model(model_config, text_emb_dim)
    if model_id.endswith("-audio"):
        print(f"Using audio mode with input_dim={model_kwargs['input_dim']}", flush=True)

    # Load collator and metrics computation
    data_collator = VSLNetCollator(feature_dtype=torch.bfloat16 if cfg.bf16 else torch.float32)
    compute_metrics = build_compute_metrics(cfg.iou_thresholds, cfg.max_span)

    # --------------------------
    # Train (run_training will rebuild datasets internally using cfg, we loaded above only to infer dims)
    # --------------------------
    print(f"[INFO] Starting training with output_dir={cfg.output_dir}", flush=True)
    print(f"[INFO] Model dims: input_dim={text_emb_dim}, query_dim={text_emb_dim}", flush=True)
    if torch.cuda.is_available():
        print(f"[INFO] CUDA devices: {torch.cuda.device_count()}  (current: {torch.cuda.current_device()})", flush=True)

    load_audio_encodings = model_id.endswith(("-multi", "-audio"))
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    trainer, test_metrics = run_training(
        cfg=cfg,
        model=model,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        load_audio_encodings=load_audio_encodings,
        tokenizer=None,  # not needed for embedding-only pipeline
    )

    model_config_path = os.path.join(trainer.args.output_dir, "model_config.json")
    with open(model_config_path, "w", encoding="utf-8") as outp:
        json.dump(
            {
                "model_id": model_id,
                "model_kwargs": model_kwargs,
                "load_audio_encodings": load_audio_encodings,
            },
            outp,
            indent=2,
            ensure_ascii=False,
        )

    try:
        end_time = time.time()
        time_delta = end_time - start_time
        days, rem = divmod(time_delta, 86400)
        hours, rem = divmod(rem, 3600)
        minutes, seconds = divmod(rem, 60)
        train_duration = f"{int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}"
        if days:
            train_duration = f"{days:02d} days, {train_duration}"
        print(f"Training completed in {train_duration}", flush=True)
    except Exception as e:
        print(f"Could not compute training duration: {e}", flush=True)
    print(f"Training done. Outputs saved to: '{trainer.args.output_dir}'", flush=True)


if __name__ == "__main__":
    main()
