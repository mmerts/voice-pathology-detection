"""Proposed system: CNN on log-mel excerpts + MLP on handcrafted features, late fusion.

Week 4-5 task. Keep the networks small (the data set is small).
"""
import torch
from torch import nn


class SmallCNN(nn.Module):
    """3 x [Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d], then global average pooling.
    Input: (batch, 1, n_mels, n_frames). Output: an embedding of size emb_dim."""

    def __init__(self, emb_dim: int = 64):
        super().__init__()
        layers, c_in = [], 1
        for c_out in (16, 32, emb_dim):
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
                       nn.MaxPool2d(2)]
            c_in = c_out
        self.body = nn.Sequential(*layers)
        self.out_dim = emb_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x).mean(dim=(2, 3))


class FeatureMLP(nn.Module):
    """Two-layer MLP on the standardized handcrafted feature vector (MFCC stats, LPC, jitter...)."""

    def __init__(self, in_dim: int, emb_dim: int = 32, dropout: float = 0.3):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(64, emb_dim), nn.ReLU())
        self.out_dim = emb_dim

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.body(f)


class FusionNet(nn.Module):
    """Concatenate the two embeddings -> Linear -> one logit (sigmoid applied in the loss).

    Either branch may be None, which gives the single-branch models of the ablation (P4).
    """

    def __init__(self, cnn: SmallCNN | None, mlp: FeatureMLP | None, dropout: float = 0.3):
        super().__init__()
        if cnn is None and mlp is None:
            raise ValueError("at least one branch is needed")
        self.cnn, self.mlp = cnn, mlp
        dim = (cnn.out_dim if cnn else 0) + (mlp.out_dim if mlp else 0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 1))

    def forward(self, spec: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        parts = []
        if self.cnn is not None:
            parts.append(self.cnn(spec))
        if self.mlp is not None:
            parts.append(self.mlp(feats))
        return self.head(torch.cat(parts, dim=1)).squeeze(1)
