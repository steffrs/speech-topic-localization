import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any

from .vslnet_text import VSLNetSentenceSpanText


class VSLNetSentenceSpanMulti(VSLNetSentenceSpanText):
    """
    VSLNet + sentence-level acoustic augmentation.

    New input:
      - audio_states: (B, T, D_enc)  # one pooled Whisper embedding per sentence

    No audio_mask needed; sentence validity is driven by attention_mask (B, T).

    Fusion happens in d_model space BEFORE the shared encoder:
      - "sum":     Ve0 = Ve_text0 + Ve_ac0
      - "concat":  Ve0 = Linear([Ve_text0; Ve_ac0]) -> d_model
      - "gated":   alpha = sigmoid(MLP([Ve_text0; Ve_ac0])); Ve0 = alpha*Ve_text0 + (1-alpha)*Ve_ac0

    Outputs and loss are identical to the base class.
    """

    def __init__(
        self,
        # ---- base VSLNet args ----
        input_dim: int,
        query_dim: Optional[int] = None,
        d_model: int = 256,
        n_heads: int = 8,
        conv_kernel: int = 7,
        n_convs: int = 4,
        dropout: float = 0.1,
        use_qgh: bool = True,
        qgh_extension_ratio: float = 0.1,
        label_ignore_index: int = -100,
        # ---- audio-specific args ----
        acoustic_in_dim: int = 1280,      # your new sentence-level Whisper emb size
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
            use_qgh=use_qgh,
            qgh_extension_ratio=qgh_extension_ratio,
            label_ignore_index=label_ignore_index,
        )

        # Map sentence-level acoustic embeddings to d_model
        self.acoustic_proj = nn.Linear(acoustic_in_dim, d_model)
        self.l2norm_acoustic = l2norm_acoustic

        # Fusion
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
        context_embs: torch.Tensor,                 # (B, T, Din_text)
        query_embs: torch.Tensor,                   # (B, L, Dq) or (B, Dq) with L=1
        attention_mask: Optional[torch.Tensor] = None,  # (B, T)
        query_mask: Optional[torch.Tensor] = None,      # (B, L)
        start_position: Optional[torch.Tensor] = None,  # (B,)
        end_position: Optional[torch.Tensor] = None,    # (B,)
        # ---- new audio input ----
        audio_states: Optional[torch.Tensor] = None,    # (B, T, D_enc)
    ) -> Dict[str, Any]:

        # 1) Project text sentence embeddings to d_model
        Ve_text0 = self.ctx_proj(context_embs)  # (B, T, d_model)

        # 2) Optional acoustic path (sentence-level)
        if audio_states is not None:
            if self.l2norm_acoustic:
                audio_states = F.normalize(audio_states, p=2, dim=-1)

            Ve_ac0 = self.acoustic_proj(audio_states)  # (B, T, d_model)

            # Zero-out acoustic features at padded sentences for numerical sanity
            if attention_mask is not None:
                Ve_ac0 = Ve_ac0 * attention_mask.unsqueeze(-1).float()

            Ve0 = self._fuse_text_acoustic(Ve_text0, Ve_ac0)
        else:
            Ve0 = Ve_text0

        # 3) Shared encoder for context & query (same as base)
        Q0 = self.qry_proj(query_embs)                       # (B, L, d_model)
        Ve = self.encoder(Ve0, attention_mask)               # (B, T, d_model)
        Qe = self.encoder(Q0, query_mask)                    # (B, L, d_model)

        # 4) CQA
        Vq = self.cqa(Ve, Qe, attention_mask, query_mask)    # (B, T, d_model)

        # 5) QGH (optional)
        outputs: Dict[str, Any] = {}
        if self.use_qgh:
            qgh_out = self.qgh(Vq, Qe, query_mask)
            Vq_for_head = qgh_out["Vq_e"]
            outputs["highlight_logits"] = qgh_out["highlight_logits"]
            outputs["highlight_mask"] = qgh_out["highlight_mask"]
        else:
            Vq_for_head = Vq

        # 6) Span head
        span_out = self.span_head(Vq_for_head, attention_mask)
        outputs["start_logits"] = span_out["start_logits"]
        outputs["end_logits"]   = span_out["end_logits"]

        # 7) Loss (same as base)
        if (start_position is not None) and (end_position is not None):
            Bsz, Tlen = outputs["start_logits"].size()
            sp = start_position.clamp(min=0, max=Tlen - 1)
            ep = end_position.clamp(min=0, max=Tlen - 1)

            span_loss = 0.5 * (
                self.ce(outputs["start_logits"], sp) +
                self.ce(outputs["end_logits"], ep)
            )

            if self.use_qgh:
                y_h = torch.zeros_like(outputs["start_logits"])
                for b in range(Bsz):
                    s = sp[b].item()
                    e = ep[b].item()
                    if s == self.label_ignore_index or e == self.label_ignore_index:
                        continue
                    Ls = max(1, e - s + 1)
                    ext = int(round(self.qgh_extension_ratio * Ls))
                    ss = max(0, s - ext)
                    ee = min(Tlen - 1, e + ext)
                    y_h[b, ss:ee + 1] = 1.0
                if attention_mask is not None:
                    y_h = y_h * attention_mask.float()
                hl_loss = self.bce(outputs["highlight_logits"], y_h)
                outputs["loss"] = span_loss + hl_loss
            else:
                outputs["loss"] = span_loss

        return outputs

