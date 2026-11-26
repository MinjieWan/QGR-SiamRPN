from __future__ import annotations

import numpy as np

ANTIUAV410_ANCHORS = ((66, 61), (73, 55), (80, 48), (90, 39), (97, 34))


def make_anchors(anchor_wh=ANTIUAV410_ANCHORS, score_size: int = 25, stride: int = 8) -> np.ndarray:
    anchor_wh = np.asarray(anchor_wh, dtype=np.float32)
    origin = -(score_size // 2) * stride
    grid = origin + np.arange(score_size, dtype=np.float32) * stride
    xx, yy = np.meshgrid(grid, grid)
    centers = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=1)
    result = np.empty((len(anchor_wh) * score_size * score_size, 4), dtype=np.float32)
    area = score_size * score_size
    for anchor_id, (width, height) in enumerate(anchor_wh):
        sl = slice(anchor_id * area, (anchor_id + 1) * area)
        result[sl, :2] = centers
        result[sl, 2:] = (width, height)
    return result


def center_iou(anchors: np.ndarray, box: np.ndarray) -> np.ndarray:
    anchors = np.asarray(anchors, dtype=np.float32)
    box = np.asarray(box, dtype=np.float32)
    a1 = anchors[:, :2] - anchors[:, 2:] / 2
    a2 = anchors[:, :2] + anchors[:, 2:] / 2
    b1, b2 = box[:2] - box[2:] / 2, box[:2] + box[2:] / 2
    inter = np.maximum(0, np.minimum(a2, b2) - np.maximum(a1, b1))
    inter_area = inter[:, 0] * inter[:, 1]
    union = anchors[:, 2] * anchors[:, 3] + box[2] * box[3] - inter_area
    return inter_area / np.maximum(union, 1e-6)


def encode_boxes(anchors: np.ndarray, box: np.ndarray) -> np.ndarray:
    anchors = np.asarray(anchors, dtype=np.float32)
    box = np.asarray(box, dtype=np.float32)
    target = np.empty_like(anchors)
    target[:, :2] = (box[:2] - anchors[:, :2]) / anchors[:, 2:]
    target[:, 2:] = np.log(np.maximum(box[2:], 1e-4) / anchors[:, 2:])
    return target


def decode_boxes(anchors: np.ndarray, delta: np.ndarray) -> np.ndarray:
    anchors = np.asarray(anchors, dtype=np.float32)
    delta = np.asarray(delta, dtype=np.float32)
    output = np.empty_like(delta)
    output[:, :2] = delta[:, :2] * anchors[:, 2:] + anchors[:, :2]
    output[:, 2:] = np.exp(np.clip(delta[:, 2:], -10, 10)) * anchors[:, 2:]
    return output
