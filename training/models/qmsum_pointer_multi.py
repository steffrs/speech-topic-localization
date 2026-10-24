# qmsum_pointer_multi.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any

from .qmsum_pointer_text import (
    QMSumPointerSentenceLocatorText,   # base (text-only) class
    QANetStyleEncoder,             # shared encoder block already used in base
    QueryPooling,                  # self-attentive query pooling
    PointerDecoder,                # two-step start/end pointer
)


NEG_HIGH = -1e9


class QMSumPointerSentenceLocatorMulti(QMSumPointerSentenceLocatorText):
    """
    QMSum-style Pointer Locator with sentence-level acoustic augmentation.

    New input:
      - audio_states: (B, T, D_enc)  # one pooled Whisper (or similar) embedding per sentence

    Fusion happens in d_model space BEFORE the (optional) shared encoder:
      - "sum":     Ve0 = Ve_text0 + Ve_ac0
      - "concat":  Ve0 = Linear([Ve_text0; Ve_ac0]) -> d_model
      - "gated":   gates = sigmoid(MLP([Ve_text0; Ve_ac0]));
                   Ve0 = gates*Ve_text0 + (1-gates)*Ve_ac0

    I/O matches VSLNetSentenceSpanMulti and QMSumPointerSentenceLocatorText:
      forward(context_embs, query_embs, attention_mask, query_mask,
              start_position, end_position, audio_states=None)
    """

    def __init__(
        self,
        # ---- base (text-only) args ----
        input_dim: int,
        query_dim: Optional[int] = None,
        d_model: int = 256,
        n_heads: int = 8,
        conv_kernel: int = 7,
        n_convs: int = 4,
        dropout: float = 0.1,
        teacher_force_end: bool = True,
        use_soft_start_ctx: bool = True,
        pointer_hidden_dim: Optional[int] = None,
        label_ignore_index: int = -100,
        use_encoder: bool = True,
        # audio-specific args
        acoustic_in_dim: int = 1280,      # sentence-level Whisper embedding size
        fusion_mode: str = "gated",       # "sum" | "concat" | "gated"
        fusion_dropout: float = 0.1,
        l2norm_acoustic: bool = False,
    ):
        super().__init__(
            input_dim=input_dim,
            query_dim=query_dim,
            d_model=d_model,
            n_heads=n_heads,
            conv_kernel=conv_kernel,
            n_convs=n_convs,
            dropout=dropout,
            teacher_force_end=teacher_force_end,
            use_soft_start_ctx=use_soft_start_ctx,
            pointer_hidden_dim=pointer_hidden_dim,
            label_ignore_index=label_ignore_index,
            use_encoder=use_encoder,
        )

        # Map sentence-level acoustic embeddings -> d_model
        self.acoustic_proj = nn.Linear(acoustic_in_dim, d_model)
        self.l2norm_acoustic = l2norm_acoustic

        # Fusion config
        fusion_mode = fusion_mode.lower()
        if fusion_mode not in {"sum", "concat", "gated"}:
            raise ValueError(f"fusion_mode must be 'sum'|'concat'|'gated', got {fusion_mode}")
        self.fusion_mode = fusion_mode

        if self.fusion_mode == "concat":
            self.fuse_linear = nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.ReLU(inplace=True),
                nn.Dropout(fusion_dropout),
            )
        elif self.fusion_mode == "gated":
            self.gate_mlp = nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.ReLU(inplace=True),
                nn.Linear(d_model, d_model),
                nn.Sigmoid(),
            )
            self.fuse_drop = nn.Dropout(fusion_dropout)

        # Init new layers
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _fuse_text_acoustic(self, Ve_text0: torch.Tensor, Ve_ac0: torch.Tensor) -> torch.Tensor:
        if self.fusion_mode == "sum":
            return Ve_text0 + Ve_ac0
        elif self.fusion_mode == "concat":
            return self.fuse_linear(torch.cat([Ve_text0, Ve_ac0], dim=-1))
        else:  # "gated"
            gates = self.gate_mlp(torch.cat([Ve_text0, Ve_ac0], dim=-1))  # (B, T, d_model)
            out = gates * Ve_text0 + (1.0 - gates) * Ve_ac0
            return self.fuse_drop(out)

    def forward(
        self,
        context_embs: torch.Tensor,                    # (B, T, Din_text)
        query_embs: torch.Tensor,                      # (B, L, Dq) or (B, Dq) w/ L=1
        attention_mask: Optional[torch.Tensor] = None, # (B, T)  1=valid sentence
        query_mask: Optional[torch.Tensor] = None,     # (B, L)
        start_position: Optional[torch.Tensor] = None, # (B,)
        end_position: Optional[torch.Tensor] = None,   # (B,)
        # ---- new audio input ----
        audio_states: Optional[torch.Tensor] = None,   # (B, T, D_enc)
    ) -> Dict[str, Any]:
        """
        Returns dict with:
          - 'start_logits': (B, T)
          - 'end_logits':   (B, T)
          - 'loss' (optional)
        """
        # 1) Project text sentence embeddings -> d_model
        Ve_text0 = self.ctx_proj(context_embs)  # (B, T, d_model)

        # 2) Optional acoustic path (sentence-level)
        if audio_states is not None:
            if self.l2norm_acoustic:
                audio_states = F.normalize(audio_states, p=2, dim=-1)

            Ve_ac0 = self.acoustic_proj(audio_states)  # (B, T, d_model)

            # Zero-out acoustic features at padded sentences for numerical stability
            if attention_mask is not None:
                Ve_ac0 = Ve_ac0 * attention_mask.unsqueeze(-1).float()

            Ve0 = self._fuse_text_acoustic(Ve_text0, Ve_ac0)
        else:
            Ve0 = Ve_text0

        # 3) (Optional) shared encoder for context & query (same as base)
        Q0 = self.qry_proj(query_embs)  # (B, L, d_model)

        if self.use_encoder:
            Ve = self.encoder(Ve0, attention_mask)   # (B, T, d_model)
            Qe = self.encoder(Q0, query_mask)        # (B, L, d_model)
        else:
            Ve, Qe = Ve0, Q0

        # 4) Query summary h_Q (self-attentive pooling)
        hQ = self.q_pool(Qe, query_mask)             # (B, d_model)

        # 5) Pointer decode: start then end (end conditioned on start context)
        gold_start = start_position if (start_position is not None) else None
        out = self.pointer(Ve, hQ, attention_mask=attention_mask, gold_start=gold_start)

        outputs: Dict[str, Any] = {
            "start_logits": out["start_logits"],
            "end_logits":   out["end_logits"],
        }

        # 6) Loss (single-span CE on start/end), identical to base
        if (start_position is not None) and (end_position is not None):
            B, T = out["start_logits"].size()
            s = start_position.clamp(min=0, max=T - 1)
            e = end_position.clamp(min=0, max=T - 1)
            loss = 0.5 * (
                self.ce(out["start_logits"], s) +
                self.ce(out["end_logits"],   e)
            )
            outputs["loss"] = loss

        return outputs

