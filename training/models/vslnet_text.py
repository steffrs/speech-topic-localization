import math
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F


NEG_HIGH = -1e9
POS_HIGH = 1e9


class QANetStyleEncoder(nn.Module):
    """
    A single encoder block approximating the paper’s CMF (Convs + Multi-Head Attn + FFN)
    from VSLNet Sec. 3.2. Kept lightweight for sentence-level sequences.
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
        # Conv stack (temporal)
        for conv, ln in zip(self.convs, self.conv_norms):
            residual = x
            y = conv(x.transpose(1, 2)).transpose(1, 2)  # (B, T, D)
            y = F.relu(y, inplace=True)
            y = self.dropout(y)
            x = ln(residual + y)

        # Multi-head self-attention
        residual = x
        attn_mask = None
        if mask is not None:
            # nn.MultiheadAttention expects True for masked positions
            attn_mask = (~mask.bool())  # (B, T)
        y, _ = self.mha(x, x, x, key_padding_mask=attn_mask)
        y = self.dropout(y)
        x = self.mha_norm(residual + y)

        # FFN
        residual = x
        y = self.ffn(x)
        x = self.ffn_norm(residual + y)
        return x


class ContextQueryAttention(nn.Module):
    """
    BiDAF/QANet-style CQA from VSLNet Sec. 3.3:
      S_{i,j} = w^T [c_i; q_j; c_i ⊙ q_j]
      A = softmax_row(S) * Qe
      B = softmax_row(S) * softmax_col(S)^T * Ve
      Vq = FFN([Ve; A; Ve ⊙ A; Ve ⊙ B])
    """
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.sim_w = nn.Linear(3 * d_model, 1, bias=False)
        self.out = nn.Sequential(
            nn.Linear(4 * d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        Ve: torch.Tensor,           # (B, T, D) encoded context/sentences
        Qe: torch.Tensor,           # (B, L, D) encoded query tokens or query embedding sequence
        c_mask: Optional[torch.Tensor] = None,  # (B, T)
        q_mask: Optional[torch.Tensor] = None,  # (B, L)
    ) -> torch.Tensor:
        B, T, D = Ve.size()
        L = Qe.size(1)

        # Build pairwise features for similarity S
        c_expand = Ve.unsqueeze(2).expand(B, T, L, D)
        q_expand = Qe.unsqueeze(1).expand(B, T, L, D)
        cq_mul = c_expand * q_expand
        sim_in = torch.cat([c_expand, q_expand, cq_mul], dim=-1)  # (B, T, L, 3D)
        S = self.sim_w(sim_in).squeeze(-1)                        # (B, T, L)

        # Masks
        if q_mask is not None:
            S = S.masked_fill(q_mask.unsqueeze(1) == 0, NEG_HIGH)
        Sr = torch.softmax(S, dim=2)  # row-normalized over query length

        if c_mask is not None:
            S = S.masked_fill(c_mask.unsqueeze(2) == 0, NEG_HIGH)
        Sc = torch.softmax(S, dim=1)  # column-normalized over context length

        # A = Sr * Qe
        A = Sr @ Qe  # (B, T, D)

        # B = Sr * Sc^T * Ve
        Bmat = Sr @ Sc.transpose(1, 2)  # (B, T, T)
        B_feat = Bmat @ Ve               # (B, T, D)

        Vq = torch.cat([Ve, A, Ve * A, Ve * B_feat], dim=-1)  # (B, T, 4D)
        Vq = self.out(Vq)  # (B, T, D)
        return Vq


class QueryGuidedHighlighting(nn.Module):
    """
    QGH from VSLNet Sec. 3.5:
      h_Q = self-attn(Qe) -> query summary
      V̄_q[t] = concat(Vq[t], h_Q)
      Sh = sigmoid(Conv1D(V̄_q))  -> (B, T)
      Vq^e[t] = Sh[t] * V̄_q[t]
    """
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.q_att_w = nn.Linear(d_model, 1, bias=False)  # Bahdanau-style score over query tokens
        self.proj = nn.Linear(d_model + d_model, d_model)  # compress concat back to d_model
        self.conv = nn.Conv1d(d_model + d_model, 1, kernel_size=3, padding=1)  # produces highlight logit per step
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        Vq: torch.Tensor,        # (B, T, D)
        Qe: torch.Tensor,        # (B, L, D)
        q_mask: Optional[torch.Tensor] = None   # (B, L)
    ) -> Dict[str, torch.Tensor]:
        B, T, D = Vq.shape

        # Self-attentive query pooling -> h_Q (B, D)
        att = self.q_att_w(Qe).squeeze(-1)  # (B, L)
        if q_mask is not None:
            att = att.masked_fill(q_mask == 0, NEG_HIGH)
        a = torch.softmax(att, dim=1)  # (B, L)
        hQ = (a.unsqueeze(-1) * Qe).sum(dim=1)  # (B, D)

        # Build V̄_q and highlight logits
        hQ_rep = hQ.unsqueeze(1).expand(B, T, D)            # (B, T, D)
        Vbar = torch.cat([Vq, hQ_rep], dim=-1)              # (B, T, 2D)

        # Conv expects (B, C, T)
        hl_logits = self.conv(Vbar.transpose(1, 2)).squeeze(1)  # (B, T)
        hl_logits = torch.nan_to_num(hl_logits, neginf=NEG_HIGH, posinf=POS_HIGH)
        Sh = torch.sigmoid(hl_logits)                           # (B, T)

        # Apply highlighting (element-wise scaling)
        Vq_e = Sh.unsqueeze(-1) * Vbar  # (B, T, 2D)
        Vq_e = self.proj(self.dropout(Vq_e))  # (B, T, D)

        return {"Vq_e": Vq_e, "highlight_logits": hl_logits, "highlight_mask": Sh}


class ConditionedSpanPredictor(nn.Module):
    """
    VSLNet Sec. 3.4:
      h_s = UniLSTM_start(v_q_t)
      h_e = UniLSTM_end(h_s_t)
      S_s[t] = W_s [h_s_t ; v_q_t] + b_s
      S_e[t] = W_e [h_e_t ; v_q_t] + b_e
    """
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.lstm_start = nn.LSTM(input_size=d_model, hidden_size=d_model, num_layers=1, batch_first=True, bidirectional=False)
        self.lstm_end   = nn.LSTM(input_size=d_model, hidden_size=d_model, num_layers=1, batch_first=True, bidirectional=False)
        self.drop = nn.Dropout(dropout)
        self.fc_s = nn.Linear(2 * d_model, 1)
        self.fc_e = nn.Linear(2 * d_model, 1)

    def forward(self, Vq_for_head: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        # Start LSTM on Vq
        h_s, _ = self.lstm_start(Vq_for_head)  # (B, T, D)
        h_s = self.drop(h_s)

        # End LSTM conditioned on h_s
        h_e, _ = self.lstm_end(h_s)           # (B, T, D)
        h_e = self.drop(h_e)

        # Scores
        start_logits = self.fc_s(torch.cat([h_s, Vq_for_head], dim=-1)).squeeze(-1)  # (B, T)
        end_logits   = self.fc_e(torch.cat([h_e, Vq_for_head], dim=-1)).squeeze(-1)  # (B, T)

        if mask is not None:
            start_logits = start_logits.masked_fill(mask == 0, NEG_HIGH)
            end_logits   = end_logits.masked_fill(mask == 0, NEG_HIGH)

        return {"start_logits": start_logits, "end_logits": end_logits}


class VSLNetSentenceSpanText(nn.Module):
    """
    VSLNet-style span detector for sentence-level chapter grounding.

    Forward:
      - context_embs: (B, T, D_in)   sentence embeddings
      - query_embs:   (B, L, Dq)     query/token embeddings (or a single vector repeated across L=1)
      - attention_mask: (B, T)       1=valid sentence, 0=pad
      - query_mask:     (B, L)       1=valid token, 0=pad
      - start_position: (B,)        gold start sentence index (optional, for loss)
      - end_position:   (B,)        gold end sentence index (optional, for loss)

    Returns:
      dict with start_logits, end_logits, (optional) highlight_logits, and loss (if labels provided).
    """
    def __init__(
        self,
        input_dim: int,
        query_dim: Optional[int] = None,
        d_model: int = 128,  # original paper uses 128, other works use 256 (ICCV 23 long-video grounding)
        n_heads: int = 8,
        conv_kernel: int = 7,
        n_convs: int = 4,
        dropout: float = 0.1,
        use_qgh: bool = True,
        qgh_extension_ratio: float = 0.1,  # α from the paper (used to generate Y_h)
        label_ignore_index: int = -100,
    ):
        super().__init__()
        qdim = input_dim if query_dim is None else query_dim

        # Project inputs to common d_model
        self.ctx_proj = nn.Linear(input_dim, d_model)
        self.qry_proj = nn.Linear(qdim, d_model)

        # Shared QANet-style encoder
        self.encoder = QANetStyleEncoder(d_model, n_heads=n_heads, conv_kernel=conv_kernel, n_convs=n_convs, dropout=dropout)

        # CQA
        self.cqa = ContextQueryAttention(d_model, dropout=dropout)

        # QGH
        self.use_qgh = use_qgh
        if self.use_qgh:
            self.qgh = QueryGuidedHighlighting(d_model, dropout=dropout)
        self.qgh_extension_ratio = qgh_extension_ratio

        # Conditioned span predictor
        self.span_head = ConditionedSpanPredictor(d_model, dropout=dropout)

        # Losses
        self.ce = nn.CrossEntropyLoss(ignore_index=label_ignore_index)
        self.bce = nn.BCEWithLogitsLoss()

        self.label_ignore_index = label_ignore_index

    def forward(
        self,
        context_embs: torch.Tensor,                    # (B, T, Din)
        query_embs: torch.Tensor,                      # (B, Din)
        attention_mask: Optional[torch.Tensor] = None, # (B, T)
        query_mask: Optional[torch.Tensor] = None,     # (B, L)
        start_position: Optional[torch.Tensor] = None,# (B,)
        end_position: Optional[torch.Tensor] = None,  # (B,)
    ) -> Dict[str, Any]:

        # Project to d_model
        Ve0 = self.ctx_proj(context_embs)  # (B, T, D)
        Q0  = self.qry_proj(query_embs)    # (B, L, D)

        # Encode (shared encoder for both, weight sharing per paper)
        Ve = self.encoder(Ve0, attention_mask)  # (B, T, D)
        Qe = self.encoder(Q0, query_mask)       # (B, L, D)

        # Context-Query Attention -> Vq
        Vq = self.cqa(Ve, Qe, attention_mask, query_mask)  # (B, T, D)

        # Query-Guided Highlighting (optional)
        outputs = {}
        if self.use_qgh:
            qgh_out = self.qgh(Vq, Qe, query_mask)    # Vq_e, highlight_logits, highlight_mask
            Vq_for_head = qgh_out["Vq_e"]
            outputs["highlight_logits"] = qgh_out["highlight_logits"]
            outputs["highlight_mask"] = qgh_out["highlight_mask"]
        else:
            Vq_for_head = Vq

        # Conditioned span predictor
        span_out = self.span_head(Vq_for_head, attention_mask)
        start_logits = span_out["start_logits"]  # (B, T)
        end_logits   = span_out["end_logits"]    # (B, T)

        outputs.update({"start_logits": start_logits, "end_logits": end_logits})

        # Compute loss if labels provided
        if (start_position is not None) and (end_position is not None):
            # Clamp labels into valid range if needed
            B, T = start_logits.size()
            start_position = start_position.clamp(min=0, max=T - 1)
            end_position   = end_position.clamp(min=0, max=T - 1)

            span_loss = 0.5 * (self.ce(start_logits, start_position) + self.ce(end_logits, end_position))

            if self.use_qgh:
                # Build Y_h from gold span with extension ratio α (Sec. 3.5)
                y_h = torch.zeros_like(start_logits)
                for b in range(B):
                    s = start_position[b].item()
                    e = end_position[b].item()
                    if s == self.label_ignore_index or e == self.label_ignore_index:
                        continue
                    L = max(1, e - s + 1)
                    ext = int(round(self.qgh_extension_ratio * L))
                    ss = max(0, s - ext)
                    ee = min(T - 1, e + ext)
                    y_h[b, ss:ee + 1] = 1.0
                # mask out pads
                if attention_mask is not None:
                    y_h = y_h * attention_mask.float()
                hl_loss = self.bce(outputs["highlight_logits"], y_h)
                loss = span_loss + hl_loss
            else:
                loss = span_loss

            outputs["loss"] = loss

        return outputs
