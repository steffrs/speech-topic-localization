import json
from pathlib import Path
from typing import Any
import secrets
from datetime import datetime


def load_json_data(filepath: str | Path) -> Any:
    with open(filepath, "r", encoding="utf-8") as inp:
        data = json.load(inp)
    return data


def get_experiment_id(prefix: str | None = None) -> str:
    time_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    short_id = secrets.token_hex(3)
    full_id = f"{time_id}_{short_id}"
    if prefix:
        full_id = f"{prefix}_{full_id}"
    return full_id


def count_and_print_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"- Model: total parameters: {total_params:,}", flush=True)
    print(f"- Model: trainable parameters: {trainable_params:,}", flush=True)
