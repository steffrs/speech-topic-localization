import math
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F


NEG_HIGH = -1e9
POS_HIGH = 1e9


class QANetStyleEncoder(nn.Module):
    """
    Same lightweight encoder block you used in VSLNetSentenceSpanText:
    Convs + Multi-Head Self-Attn + FFN (QANet-style).
    """
    def __init__(self, d_model: int, n_heads: int = 8, conv_kernel: int = 7, n_convs: int = 4, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        self.convs = nn.ModuleList([
            nn.Conv1d(d_model, d_model, kernel_size=conv_kernel, padding=conv_kernel // 2, groups=1)
            for _ in range(n_convs)
        ])
        self.conv_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_convs)])

        self.mha = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.mha_norm = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: (B, T, D), mask: (B, T) with 1=valid
        """
        # Temporal conv stack
        for conv, ln in zip(self.convs, self.conv_norms):
            residual = x
            y = conv(x.transpose(1, 2)).transpose(1, 2)  # (B, T, D)
            y = F.relu(y, inplace=True)
            x = ln(residual + y)

        # Self-attention
        residual = x
        attn_mask = None
        if mask is not None:
            attn_mask = (~mask.bool())
        y, _ = self.mha(x, x, x, key_padding_mask=attn_mask)
        x = self.mha_norm(residual + y)

        # FFN
        residual = x
        y = self.ffn(x)
        x = self.ffn_norm(residual + y)
        return x


class QueryPooling(nn.Module):
    """
    Self-attentive pooling over query tokens -> query summary h_Q (B, D).
    """
    def __init__(self, d_model: int):
        super().__init__()
        self.w = nn.Linear(d_model, 1, bias=False)

    def forward(self, Qe: torch.Tensor, q_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Qe: (B, L, D), q_mask: (B, L)
        att = self.w(Qe).squeeze(-1)  # (B, L)
        if q_mask is not None:
            att = att.masked_fill(q_mask == 0, NEG_HIGH)
        a = torch.softmax(att, dim=1)
        hQ = torch.bmm(a.unsqueeze(1), Qe).squeeze(1)  # (B, D)
        return hQ


class PointerDecoder(nn.Module):
    """
    Two-step pointer decoder:
      Step 1 (start):  e_s[t] = v_s^T tanh(Wc_s * c_t + Wq_s * hQ + b_s)
      Step 2 (end):    e_e[t] = v_e^T tanh(Wc_e * c_t + Wq_e * hQ + Ws_e * ctx_start + b_e)
    where ctx_start is a context vector derived from the (gold or predicted) start.

    This mirrors the Pointer Network behavior described/used for QMSum's Locator:
    "Pointer Network will point to the start turn and the end turn for each query."
    (We implement single-span decoding; training uses CE on start/end.)  # NAACL'21 QMSum
    """
    def __init__(
        self,
        d_model: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
        teacher_force_end: bool = True,
        use_soft_start_ctx: bool = True,
    ):
        super().__init__()
        self.teacher_force_end = teacher_force_end
        self.use_soft_start_ctx = use_soft_start_ctx  # if False at inference, use argmax start
        hidden_dim = d_model if hidden_dim is None else int(hidden_dim)
        self.d_model = d_model
        self.hidden_dim = hidden_dim

        self.Wc_s = nn.Linear(d_model, hidden_dim, bias=True)
        self.Wq_s = nn.Linear(d_model, hidden_dim, bias=False)
        self.v_s  = nn.Linear(hidden_dim, 1, bias=False)

        self.Wc_e = nn.Linear(d_model, hidden_dim, bias=True)
        self.Wq_e = nn.Linear(d_model, hidden_dim, bias=False)
        self.Ws_e = nn.Linear(d_model, hidden_dim, bias=False)
        self.v_e  = nn.Linear(hidden_dim, 1, bias=False)

        self.drop = nn.Dropout(dropout)

    def _attend(self, ctx: torch.Tensor, hQ: torch.Tensor, Wc: nn.Linear, Wq: nn.Linear, v: nn.Linear) -> torch.Tensor:
        """
        Generic Bahdanau-style attention score over ctx given hQ.
        ctx: (B, T, D), hQ: (B, D)
        returns logits: (B, T)
        """
        B, T, _ = ctx.size()
        # Project
        ctx_proj = Wc(ctx)                                      # (B, T, H)
        hQ_proj  = Wq(hQ).unsqueeze(1).expand(B, T, self.hidden_dim)  # (B, T, H)
        e = torch.tanh(ctx_proj + hQ_proj)                      # (B, T, H)
        e = self.drop(e)
        logits = v(e).squeeze(-1)                       # (B, T)
        return logits

    def forward(
        self,
        ctx: torch.Tensor,                 # (B, T, D) encoded sentence features
        hQ: torch.Tensor,                  # (B, D) query summary
        attention_mask: Optional[torch.Tensor] = None,  # (B, T)
        gold_start: Optional[torch.Tensor] = None       # (B,) sentence index for teacher forcing
    ) -> Dict[str, torch.Tensor]:
        # Step 1: start pointer
        start_logits = self._attend(ctx, hQ, self.Wc_s, self.Wq_s, self.v_s)  # (B, T)
        if attention_mask is not None:
            start_logits = start_logits.masked_fill(attention_mask == 0, NEG_HIGH)

        # Build start context vector for end pointer
        with torch.no_grad():
            if self.teacher_force_end and (gold_start is not None):
                # Hard one-hot over gold start
                B, T, D = ctx.size()
                one_hot = F.one_hot(gold_start.clamp(min=0, max=T-1), num_classes=T).float()  # (B, T)
                ctx_start = torch.bmm(one_hot.unsqueeze(1), ctx).squeeze(1)  # (B, D)
            else:
                # Use predicted start distribution
                if self.use_soft_start_ctx:
                    p_start = torch.softmax(start_logits, dim=1)              # (B, T)
                    ctx_start = torch.bmm(p_start.unsqueeze(1), ctx).squeeze(1)  # (B, D)
                else:
                    idx = torch.argmax(start_logits, dim=1)                   # (B,)
                    B, T, D = ctx.size()
                    one_hot = F.one_hot(idx, num_classes=T).float()           # (B, T)
                    ctx_start = torch.bmm(one_hot.unsqueeze(1), ctx).squeeze(1)  # (B, D)

        # Step 2: end pointer (conditioned on ctx_start)
        B, T, _ = ctx.size()
        hQ_proj  = self.Wq_e(hQ).unsqueeze(1).expand(B, T, self.hidden_dim)
        c_proj   = self.Wc_e(ctx)
        s_proj   = self.Ws_e(ctx_start).unsqueeze(1).expand(B, T, self.hidden_dim)
        e_end    = torch.tanh(c_proj + hQ_proj + s_proj)
        e_end    = self.drop(e_end)
        end_logits = self.v_e(e_end).squeeze(-1)  # (B, T)
        if attention_mask is not None:
            end_logits = end_logits.masked_fill(attention_mask == 0, NEG_HIGH)

        return {"start_logits": start_logits, "end_logits": end_logits}


class QMSumPointerSentenceLocatorText(nn.Module):
    """
    QMSum-style Locator (Pointer Network) adapted to sentence-level chapter grounding.
    I/O mirrors your VSLNetSentenceSpanText class.

    Forward:
      - context_embs: (B, T, Din)   sentence embeddings
      - query_embs:   (B, L, Dq)    query tokens or a single vector repeated across L=1
      - attention_mask: (B, T)      1=valid sentence, 0=pad
      - query_mask:     (B, L)      1=valid token, 0=pad
      - start_position: (B,)        gold start sentence index (optional)
      - end_position:   (B,)        gold end sentence index (optional)

    Returns:
      dict with 'start_logits', 'end_logits', and optional 'loss'.
    """
    def __init__(
        self,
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
        use_encoder: bool = True,  # QMSum notes removing transformer had little impact; keep switchable
    ):
        super().__init__()
        qdim = input_dim if query_dim is None else query_dim

        # Projections to common hidden size
        self.ctx_proj = nn.Linear(input_dim, d_model)
        self.qry_proj = nn.Linear(qdim, d_model)

        # Optional shared encoder (kept for parity with your VSLNet block)
        self.use_encoder = use_encoder
        if self.use_encoder:
            self.encoder = QANetStyleEncoder(d_model, n_heads=n_heads, conv_kernel=conv_kernel, n_convs=n_convs, dropout=dropout)

        # Query summary
        self.q_pool = QueryPooling(d_model)

        # Two-step pointer decoder
        self.pointer = PointerDecoder(
            d_model,
            hidden_dim=pointer_hidden_dim,
            dropout=dropout,
            teacher_force_end=teacher_force_end,
            use_soft_start_ctx=use_soft_start_ctx,
        )

        # Loss
        self.ce = nn.CrossEntropyLoss(ignore_index=label_ignore_index)
        self.label_ignore_index = label_ignore_index

    def forward(
        self,
        context_embs: torch.Tensor,                    # (B, T, Din)
        query_embs: torch.Tensor,                      # (B, L, Dq)
        attention_mask: Optional[torch.Tensor] = None, # (B, T)
        query_mask: Optional[torch.Tensor] = None,     # (B, L)
        start_position: Optional[torch.Tensor] = None, # (B,)
        end_position: Optional[torch.Tensor] = None,   # (B,)
    ) -> Dict[str, Any]:

        # Project
        Ve = self.ctx_proj(context_embs)  # (B, T, D)
        Qe = self.qry_proj(query_embs)    # (B, L, D)

        # Encode (optional)
        if self.use_encoder:
            Ve = self.encoder(Ve, attention_mask)  # (B, T, D)
            Qe = self.encoder(Qe, query_mask)      # (B, L, D)

        # Query summary h_Q
        hQ = self.q_pool(Qe, query_mask)  # (B, D)

        # Pointer decode
        gold_start = start_position if (start_position is not None) else None
        out = self.pointer(Ve, hQ, attention_mask=attention_mask, gold_start=gold_start)

        outputs: Dict[str, Any] = {
            "start_logits": out["start_logits"],
            "end_logits": out["end_logits"],
        }

        # Loss (single-span CE on start & end)
        if (start_position is not None) and (end_position is not None):
            B, T = out["start_logits"].size()
            s = start_position.clamp(min=0, max=T - 1)
            e = end_position.clamp(min=0, max=T - 1)
            loss = 0.5 * (self.ce(out["start_logits"], s) + self.ce(out["end_logits"], e))
            outputs["loss"] = loss

        return outputs
