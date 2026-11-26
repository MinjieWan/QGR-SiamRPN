from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np


def iou_xywh(left: Sequence[float] | np.ndarray, right: Sequence[float] | np.ndarray) -> float:
    l1, l2 = np.asarray(left[:2]), np.asarray(left[:2]) + np.asarray(left[2:])
    r1, r2 = np.asarray(right[:2]), np.asarray(right[:2]) + np.asarray(right[2:])
    inter = np.maximum(0.0, np.minimum(l2, r2) - np.maximum(l1, r1))
    intersection = float(inter[0] * inter[1])
    union = float(left[2] * left[3] + right[2] * right[3] - intersection)
    return float(intersection / max(union, 1e-6))


def compute_ope_metrics(
    ious: Iterable[float],
    center_errors: Iterable[float],
    failure_lengths: Iterable[int],
    presence_correct: Optional[int] = None,
    presence_total: Optional[int] = None,
) -> dict:
    iou_arr = np.asarray(list(ious), dtype=np.float64)
    err_arr = np.asarray(list(center_errors), dtype=np.float64)
    fail_list = [int(x) for x in failure_lengths]

    thresholds = np.linspace(0.0, 1.0, 21)
    if len(iou_arr) == 0:
        success_curve = [0.0] * 21
        success_auc = 0.0
        mean_iou = 0.0
        precision_20 = 0.0
    else:
        success_curve = [float(np.mean(iou_arr > t)) for t in thresholds]
        success_auc = float(np.mean(success_curve))
        mean_iou = float(np.mean(iou_arr))
        precision_20 = float(np.mean(err_arr <= 20.0))

    sustained_failure_frames = int(sum(fail_list))
    visible_frames = int(len(iou_arr))
    slr = float(sustained_failure_frames / max(1, visible_frames))

    metrics = {
        "visible_frames": visible_frames,
        "success_auc": success_auc,
        "success_curve": success_curve,
        "mean_iou": mean_iou,
        "precision_20": precision_20,
        "slr": slr,
        "sustained_failure_frames": sustained_failure_frames,
        "failure_events": len(fail_list),
        "failure_mean_duration": float(np.mean(fail_list)) if fail_list else 0.0,
        "failure_max_duration": int(max(fail_list)) if fail_list else 0,
    }
    if presence_correct is not None and presence_total is not None:
        metrics["presence_accuracy"] = float(presence_correct / max(1, presence_total))
    return metrics
