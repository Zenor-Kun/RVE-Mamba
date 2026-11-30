"""Reliability-oriented modality dropout."""

import torch
import torch.nn as nn


class ReliabilityModalityDropout(nn.Module):
    """Drop audio or visual evidence with the same policy used by the V4 LMVD path."""

    def __init__(self, p: float = 0.0, video_dim: int = 136, audio_dim: int = 128):
        super().__init__()
        self.p = float(p)
        self.video_dim = int(video_dim)
        self.audio_dim = int(audio_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p <= 0.0:
            return x

        out = x.clone()
        batch = out.size(0)
        rand = torch.rand(batch, device=out.device)
        drop_audio = (rand < self.p).view(batch, 1, 1)
        drop_video = ((rand >= self.p) & (rand < 2 * self.p)).view(batch, 1, 1)

        out[:, :, self.video_dim:self.video_dim + self.audio_dim] = (
            out[:, :, self.video_dim:self.video_dim + self.audio_dim] * (~drop_audio).float()
        )
        out[:, :, :self.video_dim] = out[:, :, :self.video_dim] * (~drop_video).float()
        return out

