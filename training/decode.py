from collections import deque
import torch
import torch.nn.functional as F


@torch.no_grad()
def decode_best_spans(
    start_logits: torch.Tensor,
    end_logits: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    max_span: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Greedy joint decoding for best (start, end) per batch item.

    Args:
        start_logits: (B, T)
        end_logits:   (B, T)
        attention_mask: (B, T) with 1 for valid, 0 for pad (optional)
        max_span: optional int constraint on (end - start + 1)

    Returns:
        pred_start: (B,) long
        pred_end:   (B,) long
        pred_score: (B,) float  (sum of log-probs at chosen start/end)
    """
    # Convert logits to log-probs for a principled joint score.
    # We avoid any (B, T, T) allocations to keep CPU RAM bounded.
    log_ps = F.log_softmax(start_logits, dim=-1)  # (B, T)
    log_pe = F.log_softmax(end_logits, dim=-1)  # (B, T)

    B, T = log_ps.shape
    neg_inf = float("-inf")

    # Mask invalid (padded) sentence positions.
    if attention_mask is not None:
        valid = attention_mask.bool()
        log_ps = log_ps.masked_fill(~valid, neg_inf)
        log_pe = log_pe.masked_fill(~valid, neg_inf)

    # Fast path (no max span): prefix-best start for each end position.
    # For each end e, best start is argmax_{s <= e} log_ps[s].
    if max_span is None:
        prefix_start_vals, prefix_start_idx = torch.cummax(log_ps, dim=1)
        joint_best_for_end = prefix_start_vals + log_pe  # (B, T)
        pred_end = torch.argmax(joint_best_for_end, dim=1)  # (B,)
        pred_start = prefix_start_idx.gather(1, pred_end.unsqueeze(1)).squeeze(1)
        pred_score = joint_best_for_end.gather(1, pred_end.unsqueeze(1)).squeeze(1)
        return pred_start.long(), pred_end.long(), pred_score

    # Max-span path: sliding-window max over start scores.
    max_span = max(int(max_span), 1)
    pred_start = torch.zeros(B, dtype=torch.long, device=log_ps.device)
    pred_end = torch.zeros(B, dtype=torch.long, device=log_ps.device)
    pred_score = torch.full((B,), neg_inf, dtype=log_ps.dtype, device=log_ps.device)

    for b in range(B):
        starts = log_ps[b]  # (T,)
        ends = log_pe[b]  # (T,)

        # Monotonic deque of candidate start indices (decreasing start score).
        dq = deque()
        best_s = 0
        best_e = 0
        best_score = neg_inf

        for e in range(T):
            # Keep only starts in window [e-max_span+1, e].
            min_s = e - max_span + 1
            while dq and dq[0] < min_s:
                dq.popleft()

            # Insert current e as a candidate start.
            s_val = starts[e].item()
            while dq and starts[dq[-1]].item() <= s_val:
                dq.pop()
            dq.append(e)

            # Best start in current window, then combine with end score at e.
            s_idx = dq[0]
            score = starts[s_idx].item() + ends[e].item()
            if score > best_score:
                best_score = score
                best_s = s_idx
                best_e = e

        pred_start[b] = best_s
        pred_end[b] = best_e
        pred_score[b] = best_score

    return pred_start, pred_end, pred_score
