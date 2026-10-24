from dataclasses import dataclass, field, fields
from typing import Any

import torch

from .models.vslnet_text import VSLNetSentenceSpanText
from .models.vslnet_multi import VSLNetSentenceSpanMulti
from .models.vslnet_audio import VSLNetSentenceSpanAudio
from .models.qmsum_pointer_text import QMSumPointerSentenceLocatorText
from .models.qmsum_pointer_multi import QMSumPointerSentenceLocatorMulti
from .models.qmsum_pointer_audio import QMSumPointerSentenceLocatorAudio


_COMMON_KEYS = {"d_model", "n_heads", "conv_kernel", "n_convs", "dropout"}
_VSLNET_KEYS = _COMMON_KEYS | {"use_qgh", "qgh_extension_ratio"}
_QMSUM_KEYS = _COMMON_KEYS | {
    "teacher_force_end", "use_soft_start_ctx", "pointer_hidden_dim",
    "label_ignore_index", "use_encoder",
}
_MULTI_KEYS = {"acoustic_in_dim", "fusion_mode", "fusion_dropout", "l2norm_acoustic"}
_AUDIO_KEYS = {"acoustic_in_dim"}

_MODEL_REGISTRY = {
    "vslnet-text": (_VSLNET_KEYS, VSLNetSentenceSpanText),
    "vslnet-multi": (_VSLNET_KEYS | _MULTI_KEYS, VSLNetSentenceSpanMulti),
    "vslnet-audio": (_VSLNET_KEYS | _AUDIO_KEYS, VSLNetSentenceSpanAudio),
    "qmsum-pointer-text": (_QMSUM_KEYS, QMSumPointerSentenceLocatorText),
    "qmsum-pointer-multi": (_QMSUM_KEYS | _MULTI_KEYS, QMSumPointerSentenceLocatorMulti),
    "qmsum-pointer-audio": (_QMSUM_KEYS | _AUDIO_KEYS, QMSumPointerSentenceLocatorAudio),
}


@dataclass
class ModelConfig:

    id: str = "vslnet-text"
    d_model: int | None = None
    n_heads: int | None = None
    conv_kernel: int | None = None
    n_convs: int | None = None
    dropout: float | None = None
    use_qgh: bool | None = None
    qgh_extension_ratio: float | None = None
    teacher_force_end: bool | None = None
    use_soft_start_ctx: bool | None = None
    pointer_hidden_dim: int | None = None
    label_ignore_index: int | None = None
    use_encoder: bool | None = None
    acoustic_in_dim: int | None = None
    fusion_mode: str | None = None
    fusion_dropout: float | None = None
    l2norm_acoustic: bool | None = None
    # Preserve explicit YAML null overrides, e.g. resetting pointer_hidden_dim.
    _provided_fields: set[str] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.id not in _MODEL_REGISTRY:
            raise ValueError(f"Unknown model_id '{self.id}'. Expected one of {list(_MODEL_REGISTRY)}.")

    @classmethod
    def from_dict(cls, options: dict[str, Any] | None = None, model_id: str | None = None):
        options = options or {}
        config = cls(id=model_id if model_id is not None else options.get("id", "vslnet-text"))
        if "id" in options and options["id"] != config.id:
            print(
                f"[WARNING] Ignoring model id override '{options['id']}' in favor of saved model_id '{config.id}'.",
                flush=True,
            )
        allowed_keys, _ = _MODEL_REGISTRY[config.id]
        for key, value in options.items():
            if key == "id":
                continue
            if key in allowed_keys:
                setattr(config, key, value)
                config._provided_fields.add(key)
            else:
                print(f"[WARNING] Ignoring unknown model key '{key}' in config for model '{config.id}'.", flush=True)
        return config


def build_model(
    config: ModelConfig,
    text_emb_dim: int,
    model_kwargs: dict[str, Any] | None = None,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Build from configured options, optionally overriding saved constructor arguments."""
    allowed_keys, model_class = _MODEL_REGISTRY[config.id]
    kwargs = dict(model_kwargs or {"input_dim": text_emb_dim, "query_dim": text_emb_dim})
    for option in fields(config):
        if not option.init or option.name == "id":
            continue
        value = getattr(config, option.name)
        if value is None and option.name not in config._provided_fields:
            continue
        if option.name not in allowed_keys:
            print(f"[WARNING] Ignoring unknown model key '{option.name}' in config for model '{config.id}'.", flush=True)
            continue
        key = "input_dim" if config.id.endswith("-audio") and option.name == "acoustic_in_dim" else option.name
        kwargs[key] = value

    if config.id.endswith("-audio") and not model_kwargs and config.acoustic_in_dim is None:
        raise ValueError(f"Model '{config.id}' requires acoustic_in_dim when no saved model arguments are provided.")

    return model_class(**kwargs), kwargs
