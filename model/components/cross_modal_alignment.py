"""Cross-modal evidence alignment loss."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalEvidenceAlignment(nn.Module):
    """Standalone RVE-Mamba wrapper for the V4 alignment-loss computation."""

    def forward(
        self,
        a_align: torch.Tensor,
        v_align: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        loss_type: str = "cosine",
    ) -> torch.Tensor:
        if padding_mask is not None:
            mask = padding_mask.unsqueeze(-1).float()
            a_align = a_align * mask
            v_align = v_align * mask
            lengths = mask.sum(dim=1).clamp(min=1e-6)
            a_global = a_align.sum(dim=1) / lengths
            v_global = v_align.sum(dim=1) / lengths
        else:
            a_global = a_align.mean(dim=1)
            v_global = v_align.mean(dim=1)

        if loss_type == "cosine":
            a_norm = F.normalize(a_global, dim=-1)
            v_norm = F.normalize(v_global, dim=-1)
            return 1.0 - (a_norm * v_norm).sum(dim=-1).mean()
        if loss_type == "l2":
            return (a_global - v_global).pow(2).mean()
        raise ValueError(f"Unsupported loss_type: {loss_type}")

