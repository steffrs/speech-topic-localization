import torch
from typing import Optional, Dict, Any

from .vslnet_text import VSLNetSentenceSpanText


class VSLNetSentenceSpanAudio(VSLNetSentenceSpanText):
    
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
        # ignoring text features here, since we run audio mode
        # Using audio enc features as context, keep the rest the same
        return super().forward(
            context_embs=audio_states,
            query_embs=query_embs,
            attention_mask=attention_mask,
            query_mask=query_mask,
            start_position=start_position,
            end_position=end_position,
        )
