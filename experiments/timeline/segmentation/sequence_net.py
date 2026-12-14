"""Compact deep temporal models with frame and boundary heads. No language encoders."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch import nn
import torch.nn.functional as F
from common import *
from model import ASRF
from train import initialize_class_refinement


class Residual(nn.Module):
    def __init__(self, width, d):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(width, width, 5, padding=2 * d, dilation=d, groups=width),
            nn.Conv1d(width, width * 2, 1),
            nn.GLU(dim=1),
            nn.Dropout(0.27),
            nn.Conv1d(width, width, 1),
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        return x + self.conv(self.norm(x.transpose(1, 2)).transpose(1, 2))


class Dual(nn.Module):
    def __init__(self, n, kind, width=96):
        super().__init__()
        self.kind = kind
        self.start = nn.Sequential(nn.Conv1d(n, width, 1), nn.GELU(), nn.Dropout(0.20))
        if kind == "tcn":
            self.seq = nn.Sequential(*(Residual(width, d) for d in (1, 2, 4, 8, 16, 32, 1, 2)))
        elif kind == "gru":
            self.local = nn.Sequential(Residual(width, 1), Residual(width, 3))
            self.seq = nn.GRU(
                width, width // 2, 2, bidirectional=True, dropout=0.3, batch_first=True
            )
        elif kind == "mix":
            self.local = nn.Sequential(*(Residual(width, d) for d in [1, 2, 4, 8, 16]))
            self.seq = nn.GRU(width, width // 2, 1, bidirectional=True, batch_first=True)
        else:
            raise KeyError(kind)
        self.norm = nn.LayerNorm(width)
        self.clf = nn.Conv1d(width, len(TOPICS), 1)
        self.br = nn.Sequential(
            nn.Conv1d(width * 2, 48, 5, padding=2), nn.GELU(), nn.Dropout(0.15), nn.Conv1d(48, 1, 1)
        )

    def forward(self, x):
        z = self.start(x)
        if self.kind == "tcn":
            h = self.seq(z)
        else:
            h = self.local(z)
            self.seq.flatten_parameters()
            g, _ = self.seq(h.transpose(1, 2).contiguous())
            h = 0.4 * h + g.transpose(1, 2)
        h = self.norm(h.transpose(1, 2)).transpose(1, 2)
        return [self.clf(h)], [self.br(torch.cat((h, z), 1))]


def make_net(n, kind):
    if kind.startswith("asrf"):
        width, depth, stages = (48, 5, 3) if kind == "asrfwide" else (32, 5, 4)
        net = ASRF(n, len(TOPICS), width=width, depth=depth, stages=stages, dropout=0.3)
        initialize_class_refinement(net.asb, len(TOPICS))
        return net
    return Dual(n, kind)


def criterion(output, y, b, weights, pos, kind):
    classes, bounds = output
    lt = []
    for z in classes:
        log = F.log_softmax(z, dim=1)
        gap = (log[:, :, 1:] - log[:, :, :-1].detach()).clamp(-4.0, 4.0).square().mean(1)
        lt.append(
            (-(log.gather(1, y[:, None])[:, 0] * weights[y]).sum() / weights[y].sum())
            + 0.12 * (gap * (1 - b[:, 1:])).mean()
        )
    lb = [F.binary_cross_entropy_with_logits(z[:, 0], b, pos_weight=pos) for z in bounds]
    return torch.stack(lt).mean() + 0.36 * torch.stack(lb).mean()
