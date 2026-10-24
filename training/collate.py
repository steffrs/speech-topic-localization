from typing import List, Dict, Any
import torch


class VSLNetCollator:
    """
    Pads sentence-level context & query embeddings.
    Optionally pads sentence-level *pooled* acoustic vectors.

    Expected dataset item:
      {
        "context_embs": (T_i, D_ctx) float tensor,
        "query_embs":   (D_q,) OR (Lq_i, D_q) float tensor,
        "start_position": int,            # optional
        "end_position":   int,            # optional
        # optional:
        "audio_states": (T_i, D_a) float/half tensor   # one acoustic vector per sentence (pooled)
      }

    Produces batch tensors compatible with:
      - text-only model forward(...)
      - audio-augmented model forward(...), when "audio_states" is present:
          audio_states: (B, T_max, D_a)
      In this setup, no separate audio_mask is needed; use the sentence attention_mask.
    """

    def __init__(self, label_ignore_index: int = -100, feature_dtype: torch.dtype = torch.bfloat16):
        self.label_ignore_index = label_ignore_index
        self.feature_dtype = feature_dtype

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        B = len(batch)

        # ---- Context dims (sentences) ----
        ctx_shapes = [b["context_embs"].shape for b in batch]
        T_max = max(s[0] for s in ctx_shapes)
        D_ctx = ctx_shapes[0][1]

        # ---- Query dims (pooled vector or token sequence) ----
        q_shapes = []
        for b in batch:
            qe = b["query_embs"]
            if qe.dim() == 1:
                q_shapes.append((1, qe.shape[0]))
            else:
                q_shapes.append((qe.shape[0], qe.shape[1]))
        Lq_max = max(s[0] for s in q_shapes)
        D_q = q_shapes[0][1]

        # ---- Allocate padded text tensors ----
        context_embs = torch.zeros(B, T_max, D_ctx, dtype=self.feature_dtype)
        attention_mask = torch.zeros(B, T_max, dtype=torch.long)
        query_embs = torch.zeros(B, Lq_max, D_q, dtype=self.feature_dtype)
        query_mask = torch.zeros(B, Lq_max, dtype=torch.long)

        start_positions = torch.full((B,), self.label_ignore_index, dtype=torch.long)
        end_positions   = torch.full((B,), self.label_ignore_index, dtype=torch.long)

        # ---- Audio presence & dims ----
        has_audio = any(("audio_states" in b) and (b["audio_states"] is not None) for b in batch)
        audio_states = None

        if has_audio:
            D_a = None
            for b in batch:
                a = b.get("audio_states", None)
                if a is not None:
                    D_a = int(a.shape[-1])
                    break
            if D_a is not None:
                audio_states = torch.zeros(B, T_max, D_a, dtype=self.feature_dtype)
            else:
                has_audio = False  # nothing valid found

        # ---- Fill batch ----
        for i, sample in enumerate(batch):
            # ----- sentences (context) -----
            ctx = sample["context_embs"].float()         # (T_i_ctx, D_ctx)
            T_i_ctx = ctx.shape[0]
            context_embs[i, :T_i_ctx] = ctx
            attention_mask[i, :T_i_ctx] = 1

            # ----- query -----
            q = sample["query_embs"].float()
            if q.dim() == 1:
                query_embs[i, 0] = q
                query_mask[i, 0] = 1
            else:
                Lq_i = q.shape[0]
                query_embs[i, :Lq_i] = q
                query_mask[i, :Lq_i] = 1

            # ----- labels (optional) -----
            if "start_position" in sample and "end_position" in sample:
                start_positions[i] = int(sample["start_position"])
                end_positions[i]   = int(sample["end_position"])

            # ----- audio (optional) -----
            if has_audio:
                a = sample.get("audio_states", None)     # (T_i_aud, D_a) or None
                if a is not None:
                    a = a.to(dtype=self.feature_dtype)
                    assert a.dim() == 2, f"audio_states must be (T_i, D_a), got {tuple(a.shape)}"
                    T_i_aud, D_local = a.shape
                    # Clamp copy length if sentence counts differ
                    T_copy = min(T_i_ctx, T_i_aud, T_max)
                    if T_copy > 0:
                        audio_states[i, :T_copy, :] = a[:T_copy, :]

        # ---- Assemble batch ----
        batch_out = {
            "context_embs": context_embs,      # (B, T_max, D_ctx)
            "query_embs": query_embs,          # (B, Lq_max, D_q)
            "attention_mask": attention_mask,  # (B, T_max)
            "query_mask": query_mask,          # (B, Lq_max)
        }

        # labels only if present
        if (start_positions != self.label_ignore_index).any() and (end_positions != self.label_ignore_index).any():
            batch_out["start_position"] = start_positions
            batch_out["end_position"]   = end_positions

        # audio only if present in this batch
        if has_audio:
            batch_out["audio_states"] = audio_states     # (B, T_max, D_a)

        return batch_out
