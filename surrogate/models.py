# SPDX-License-Identifier: AGPL-3.0-or-later
import torch
from torch import nn
from torch.nn import functional as F


class QualityNet(nn.Module):
    """Predict reference MACCS cosine from text and a molecule latent.

    The reference molecule is used to make training labels, never as an
    inference input. Text and latent normalization are checkpointed buffers.
    """

    def __init__(self, z_mean, z_std):
        super().__init__()
        self.register_buffer("z_mean", torch.as_tensor(z_mean).float().reshape(1, 24))
        self.register_buffer("z_std", torch.as_tensor(z_std).float().reshape(1, 24).clamp_min(0.1))
        self.text_net = nn.Sequential(nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 64))
        self.latent_net = nn.Sequential(nn.Linear(24, 128), nn.SiLU(), nn.Linear(128, 64))
        self.head = nn.Sequential(nn.Linear(256, 192), nn.SiLU(), nn.Linear(192, 64),
                                  nn.SiLU(), nn.Linear(64, 1))

    def forward(self, text, latent):
        t = self.text_net(F.normalize(text.float(), dim=-1))
        z = self.latent_net((latent.float() - self.z_mean) / self.z_std)
        features = torch.cat((t, z, t * z, torch.abs(t - z)), dim=-1)
        return torch.sigmoid(self.head(features).squeeze(-1))


class FingerprintNet(nn.Module):
    """Differentiable surrogate for decoder Morgan radius-3 fingerprints."""

    def __init__(self, z_mean, z_std, bits=2048):
        super().__init__()
        self.register_buffer("z_mean", torch.as_tensor(z_mean).float().reshape(1, 24))
        self.register_buffer("z_std", torch.as_tensor(z_std).float().reshape(1, 24).clamp_min(0.1))
        self.bits = int(bits)
        self.net = nn.Sequential(nn.Linear(24, 256), nn.SiLU(), nn.Linear(256, 256),
                                 nn.SiLU(), nn.Linear(256, self.bits))

    def forward(self, latent):
        return self.net((latent.float() - self.z_mean) / self.z_std)
