"""ASRF after Ishikawa et al. (WACV 2021), scaled to one-second features.
Each branch supervises its initial logits and three probability-refinement stages.
"""

import torch
from torch import nn
from torch.nn import functional as F


class DilatedResidual(nn.Module):
    def __init__(self, width, dilation, dropout):
        super().__init__()
        self.temporal = nn.Conv1d(width, width, 3, dilation=dilation, padding=dilation)
        self.project = nn.Conv1d(width, width, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.dropout(self.project(F.relu(self.temporal(x))))


def temporal_stack(width, depth, dropout):
    return nn.Sequential(*(DilatedResidual(width, 2**layer, dropout) for layer in range(depth)))


class Branch(nn.Module):
    def __init__(self, outputs, width, depth, stages, dropout):
        super().__init__()
        self.first = nn.Conv1d(width, outputs, 1)
        self.stages = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(outputs, width, 1),
                temporal_stack(width, depth, dropout),
                nn.Conv1d(width, outputs, 1),
            )
            for _ in range(stages - 1)
        )

    def forward(self, shared):
        logits = [self.first(shared)]
        for stage in self.stages:
            p = logits[-1]
            prob = p.sigmoid() if p.size(1) == 1 else p.softmax(dim=1)
            logits.append(stage(prob))
        return logits


class ASRF(nn.Module):
    def __init__(self, inputs, classes, width=32, depth=5, stages=4, dropout=0.3):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Conv1d(inputs, width, 1), temporal_stack(width, depth, dropout)
        )
        self.asb = Branch(classes, width, depth, stages, dropout)
        self.brb = Branch(1, width, depth, stages, dropout)

    def forward(self, x):
        shared = self.shared(x)
        return self.asb(shared), self.brb(shared)


def objective(outputs, x, y, b, class_weights, positive_weight):
    classes, boundaries = outputs
    # Bound average feature-difference scale independently of the feature count.
    similarity = torch.exp(-0.5 * (x[:, :, 1:] - x[:, :, :-1]).square().mean(1))
    categorical, boundary = [], []
    for logits in classes:
        logp = F.log_softmax(logits, dim=1)
        delta = (logp[:, :, 1:] - logp[:, :, :-1].detach()).clamp(-4, 4)
        smooth = (delta.square().mean(1) * similarity).mean()
        categorical.append(F.cross_entropy(logits, y, weight=class_weights) + 0.15 * smooth)
    for logits in boundaries:
        boundary.append(
            F.binary_cross_entropy_with_logits(logits[:, 0], b, pos_weight=positive_weight)
        )
    return torch.stack(categorical).mean() + 0.3 * torch.stack(boundary).mean()
