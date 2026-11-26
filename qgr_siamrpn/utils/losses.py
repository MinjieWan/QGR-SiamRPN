from __future__ import annotations

import torch
import torch.nn.functional as F


def balanced_classification_loss(
    logits: torch.Tensor, labels: torch.Tensor, max_pos: int = 32, max_neg: int = 96
) -> torch.Tensor:
    losses = []
    for sample_logits, sample_labels in zip(logits, labels):
        pos = torch.nonzero(sample_labels == 1, as_tuple=False).flatten()
        neg = torch.nonzero(sample_labels == 0, as_tuple=False).flatten()
        if pos.numel() > max_pos:
            pos = pos[torch.randperm(pos.numel(), device=pos.device)[:max_pos]]
        wanted_neg = max_neg if pos.numel() == 0 else min(max_neg, 3 * pos.numel())
        if neg.numel() > wanted_neg:
            raw = F.cross_entropy(sample_logits[neg], sample_labels[neg], reduction="none")
            neg = neg[torch.topk(raw, int(wanted_neg), sorted=False).indices]
        terms = []
        if pos.numel():
            terms.append(F.cross_entropy(sample_logits[pos], sample_labels[pos]))
        if neg.numel():
            terms.append(F.cross_entropy(sample_logits[neg], sample_labels[neg]))
        losses.append(torch.stack(terms).mean() if terms else sample_logits.sum() * 0)
    return torch.stack(losses).mean()


def regression_loss(
    prediction: torch.Tensor, target: torch.Tensor, labels: torch.Tensor, max_pos: int = 16
) -> torch.Tensor:
    losses = []
    for pred, truth, sample_labels in zip(prediction, target, labels):
        pos = torch.nonzero(sample_labels == 1, as_tuple=False).flatten()
        if pos.numel() > max_pos:
            raw = F.smooth_l1_loss(pred[pos], truth[pos], reduction="none").mean(1)
            pos = pos[torch.topk(raw, max_pos, sorted=False).indices]
        losses.append(F.smooth_l1_loss(pred[pos], truth[pos]) if pos.numel() else pred.sum() * 0)
    return torch.stack(losses).mean()


def decode_boxes_torch(anchors: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    center = delta[..., :2] * anchors[:, 2:] + anchors[:, :2]
    size = torch.exp(delta[..., 2:].clamp(-10, 10)) * anchors[:, 2:]
    return torch.cat((center, size), dim=-1)


def aligned_iou_torch(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left_min, left_max = left[..., :2] - left[..., 2:] / 2, left[..., :2] + left[..., 2:] / 2
    right_min, right_max = right[..., :2] - right[..., 2:] / 2, right[..., :2] + right[..., 2:] / 2
    intersection = (torch.minimum(left_max, right_max) - torch.maximum(left_min, right_min)).clamp_min(0).prod(-1)
    union = left[..., 2:].prod(-1) + right[..., 2:].prod(-1) - intersection
    return intersection / union.clamp_min(1e-6)


def compute_quality_targets(
    prediction: torch.Tensor, regression: torch.Tensor, labels: torch.Tensor, anchors: torch.Tensor
) -> torch.Tensor:
    with torch.no_grad():
        predicted = decode_boxes_torch(anchors, prediction)
        truth = decode_boxes_torch(anchors, regression)
        quality = aligned_iou_torch(predicted, truth)
        present = (labels == 1).any(1, keepdim=True)
        return quality * present


def sampled_quality_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    raw = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    losses = []
    for sample_loss, sample_target in zip(raw, target):
        high_count = min(32, sample_target.numel())
        high = torch.topk(sample_target, high_count, sorted=False).indices
        remaining = torch.ones_like(sample_target, dtype=torch.bool)
        remaining[high] = False
        rest = torch.nonzero(remaining, as_tuple=False).flatten()
        hard_count = min(96, rest.numel())
        hard = rest[torch.topk(sample_loss[rest], hard_count, sorted=False).indices]
        losses.append((sample_loss[high].mean() + sample_loss[hard].mean()) / 2)
    return torch.stack(losses).mean()
