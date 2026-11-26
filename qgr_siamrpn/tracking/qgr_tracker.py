from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from ..data.sequences import context_size, crop_square
from ..utils.anchors import decode_boxes
from ..utils.metrics import iou_xywh
from .base_tracker import BaseSiamRPNTracker, _inference_mode
from .config import TrackerConfig


class QGRTracker(BaseSiamRPNTracker):
    def __init__(self, model, device, config: Optional[TrackerConfig] = None) -> None:
        self.config = config or TrackerConfig()
        super().__init__(
            model=model,
            device=device,
            penalty_k=self.config.penalty_k,
            window_influence=self.config.window_influence,
            lr=self.config.update_lr,
            search_factors=self.config.search_factors,
            batch_normal=self.config.batch_normal,
        )

    def initialize(self, image: np.ndarray, box) -> None:
        super().initialize(image, box)
        self.trusted = (self.center.copy(), self.size.copy())
        self.state = "tracking"
        self.low_count = 0
        self.high_count = 0
        self.age = 0
        self.frame_from_first = 0
        self.probation_left = 0
        self.cancel_hold_left = 0
        self._reset_hypotheses()

    def _reset_hypotheses(self) -> None:
        self.raw_pending = None
        self.raw_confirm_count = 0
        self.quality_pending = None
        self.quality_confirm_count = 0
        self.quality_pending_weak = False
        self.global_pending = None
        self.global_cursor = 0
        self.global_grid_key = None
        self.global_grid = []

    def _box(self) -> np.ndarray:
        return np.asarray([*(self.center - self.size / 2), *self.size], dtype=np.float32)

    def _recovery_enabled(self) -> bool:
        return bool(self.config.use_local_recovery or self.config.use_global_recovery)

    def _evaluate_tiles(self, image: np.ndarray, centers, size: np.ndarray, factor: float, batched: bool):
        cfg = self.config
        s_z = context_size((0, 0, *size))
        side = s_z * self.search_context_size / self.model.exemplar_size * factor
        step_size = cfg.recovery_batch_size if batched else 1
        use_quality = cfg.use_quality_guidance
        proposals = []

        for offset in range(0, len(centers), step_size):
            group = centers[offset : offset + step_size]
            patches, scales = [], []
            for center in group:
                patch, scale = crop_square(image, center, side, self.model.instance_size, self.channel_average)
                patches.append(self._tensor(patch, self.device))
                scales.append(scale)

            with _inference_mode():
                tensor = torch.cat(patches, dim=0)
                if use_quality:
                    loc, cls, quality_logits = self.model.forward_quality(tensor)
                    qualities = torch.sigmoid(quality_logits.reshape(len(group), -1)).cpu().numpy()
                else:
                    loc, cls = self.model(tensor)
                    qualities = None
                n = len(group)
                scores = torch.softmax(cls.reshape(n, 2, -1).permute(0, 2, 1), dim=2)[:, :, 1].cpu().numpy()
                deltas = loc.reshape(n, 4, -1).permute(0, 2, 1).cpu().numpy()

            for tile_idx, (center, scale, score, delta) in enumerate(zip(group, scales, scores, deltas)):
                boxes = decode_boxes(self.anchors, delta)
                target = size * scale
                sp = self._change(
                    self._padded_size(boxes[:, 2], boxes[:, 3])
                    / self._padded_size(target[0], target[1])
                )
                rp = self._change((target[0] / target[1]) / (boxes[:, 2] / boxes[:, 3]))
                _ = np.exp(-(sp * rp - 1.0) * self.penalty_k)

                if use_quality:
                    quality = qualities[tile_idx]
                    selection = score * quality
                    q_val = float(quality[int(np.argmax(selection))])
                else:
                    selection = score
                    q_val = 0.0

                best_idx = int(np.argmax(selection))
                candidate = (boxes[best_idx], scale, 1.0, float(score[best_idx]), float(selection[best_idx]))
                saved = (self.center.copy(), self.size.copy(), self.s_z)
                try:
                    self.center = center.copy()
                    self.size = size.copy()
                    self.s_z = s_z
                    prop_box, prop_score = self._commit(image, candidate)
                finally:
                    self.center, self.size, self.s_z = saved

                proposals.append((float(selection[best_idx]), prop_box, float(prop_score), q_val))

        return proposals

    def _cancel_recovery(self, normal) -> bool:
        cfg = self.config
        if self.cancel_hold_left > 0:
            self.cancel_hold_left -= 1
            self.high_count = 0
            return False
        if self.global_pending is not None:
            self.high_count = 0
            return False
        self.high_count = self.high_count + 1 if normal[1] >= cfg.trusted_score else 0
        if self.high_count < cfg.trusted_frames:
            return False
        self.state = "tracking"
        self.low_count = 0
        self.high_count = 0
        self.age = 0
        self.trusted = (self.center.copy(), self.size.copy())
        self._reset_hypotheses()
        return True

    def _update_raw_hypothesis(self, box: np.ndarray, score: float) -> bool:
        cfg = self.config
        if score < cfg.recovery_score:
            self.raw_pending = None
            self.raw_confirm_count = 0
            return False
        consistent = self.raw_pending is not None and iou_xywh(box, self.raw_pending) >= cfg.confirmation_iou
        self.raw_confirm_count = self.raw_confirm_count + 1 if consistent else 1
        self.raw_pending = box.copy()
        return self.raw_confirm_count >= cfg.confirmations

    def _update_quality_hypothesis(self, box: np.ndarray, score: float) -> bool:
        cfg = self.config
        pending = self.quality_pending
        consistent = pending is not None and iou_xywh(box, pending) >= cfg.confirmation_iou
        is_strong = score >= cfg.recovery_score
        is_weak = cfg.weak_quality_score <= score < cfg.low_score

        if is_strong:
            prior_was_weak = self.quality_pending_weak
            allowed = (not prior_was_weak) or (score >= cfg.soft_strong_score)
            self.quality_confirm_count = self.quality_confirm_count + 1 if (consistent and allowed) else 1
            self.quality_pending = box.copy()
            self.quality_pending_weak = False
            return self.quality_confirm_count >= cfg.confirmations

        if is_weak:
            self.quality_pending = box.copy()
            self.quality_pending_weak = True
            self.quality_confirm_count = 1
        else:
            self.quality_pending = None
            self.quality_pending_weak = False
            self.quality_confirm_count = 0
        return False

    @staticmethod
    def _axis_centers(length: int, side: float, step: float) -> np.ndarray:
        if side >= length:
            return np.asarray([(length - 1) / 2.0], dtype=np.float32)
        half = side / 2.0
        values = list(np.arange(half, length - half + 1e-6, step))
        if not values or values[-1] < length - half - 1:
            values.append(length - half)
        return np.asarray(values, dtype=np.float32)

    def _grid(self, image: np.ndarray, side: float, anchor: np.ndarray):
        cfg = self.config
        key = (
            image.shape[1],
            image.shape[0],
            round(float(side), 3),
            round(float(anchor[0]), 2),
            round(float(anchor[1]), 2),
        )
        if key != self.global_grid_key:
            step = max(side * cfg.tile_step, 1.0)
            xs = self._axis_centers(image.shape[1], side, step)
            ys = self._axis_centers(image.shape[0], side, step)
            centers = [np.asarray((x, y), dtype=np.float32) for y in ys for x in xs]
            centers.sort(key=lambda value: float(np.sum((value - anchor) ** 2)))
            self.global_grid_key = key
            self.global_grid = centers
            self.global_cursor = 0
        return self.global_grid

    def _accept_hypothesis(self, box: np.ndarray, score: float, is_global: bool = False):
        cfg = self.config
        self.center = box[:2] + box[2:] / 2
        self.size = box[2:].copy()
        self.s_z = context_size(box)
        self.state = "tracking"
        self.low_count = 0
        self.high_count = 0
        if is_global:
            self.age = 0
        self._reset_hypotheses()
        if is_global and cfg.use_takeover_protection:
            self.probation_left = cfg.probation_frames
        return box, score

    def _local_recovery(self, image: np.ndarray):
        cfg = self.config
        self.age += 1
        if (self.age - 1) % cfg.search_interval != 0:
            return self._box(), 0.0

        anchor, trusted_size = self.trusted
        side = context_size((0, 0, *trusted_size)) * self.search_context_size / self.model.exemplar_size * cfg.tile_factor
        offsets = ((0, 0), (-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
        centers = [
            np.clip(
                anchor + np.asarray([dx, dy]) * side * cfg.tile_step,
                (0, 0),
                (image.shape[1] - 1, image.shape[0] - 1),
            ).astype(np.float32)
            for dy, dx in offsets
        ]
        proposals = self._evaluate_tiles(image, centers, trusted_size, cfg.tile_factor, batched=cfg.batch_recovery)
        _, best_box, best_score, _ = max(proposals, key=lambda item: item[0])

        if cfg.use_quality_guidance:
            ready = self._update_quality_hypothesis(best_box, best_score)
        else:
            ready = self._update_raw_hypothesis(best_box, best_score)

        if ready:
            return self._accept_hypothesis(best_box, best_score, is_global=False)
        return self._box(), 0.0

    def _global_recovery(self, image: np.ndarray):
        cfg = self.config
        self.age += 1

        if self.global_pending is not None:
            pending = self.global_pending
            pending_center = pending[:2] + pending[2:] / 2
            verify_props = self._evaluate_tiles(
                image, [pending_center], pending[2:], cfg.verification_factor, batched=False
            )
            _, box, score, _ = verify_props[0]
            self.global_pending = None
            if score >= cfg.global_score and iou_xywh(box, pending) >= cfg.confirmation_iou:
                return self._accept_hypothesis(box, score, is_global=True)

        anchor, trusted_size = self.trusted
        side = context_size((0, 0, *trusted_size)) * self.search_context_size / self.model.exemplar_size * cfg.global_factor
        grid = self._grid(image, side, anchor)
        count = min(cfg.global_tiles_per_frame, len(grid))
        centers = [grid[(self.global_cursor + idx) % len(grid)].copy() for idx in range(count)]
        self.global_cursor = (self.global_cursor + count) % len(grid)

        proposals = self._evaluate_tiles(
            image, centers, trusted_size, cfg.global_factor, batched=cfg.batch_recovery
        )
        _, box, score, _ = max(proposals, key=lambda item: item[0])
        if score >= cfg.global_score:
            self.global_pending = box.copy()
        return self._box(), 0.0

    def _step_recovery(self, image: np.ndarray):
        cfg = self.config
        use_global = cfg.use_global_recovery and self.age >= cfg.global_start_frames and (
            self.global_pending is not None or self.age % cfg.search_interval != 0
        )
        if use_global:
            return self._global_recovery(image)
        if cfg.use_local_recovery:
            return self._local_recovery(image)
        self.age += 1
        return self._box(), 0.0

    def track(self, image: np.ndarray):
        cfg = self.config
        self.frame_from_first += 1

        if self.state == "tracking":
            box, score = self._track_normal(image)
            if not self._recovery_enabled():
                return box, score

            self.low_count = self.low_count + 1 if score < cfg.low_score else 0
            self.high_count = self.high_count + 1 if score >= cfg.trusted_score else 0
            if self.high_count >= cfg.trusted_frames:
                self.trusted = (self.center.copy(), self.size.copy())

            if self.low_count >= cfg.low_frames:
                self.state = "recovery"
                self.age = 0
                self._reset_hypotheses()
                self.probation_left = 0
            elif cfg.use_takeover_protection and self.probation_left > 0:
                if self.low_count >= 2:
                    self.state = "recovery"
                    self.age = 0
                    self._reset_hypotheses()
                    self.probation_left = 0
                    self.cancel_hold_left = cfg.cancel_hold_frames
                else:
                    self.probation_left -= 1
            return box, score

        normal = self._track_normal(image)
        if self._cancel_recovery(normal):
            self.cancel_hold_left = 0
            return normal

        recovery = self._step_recovery(image)
        if self.state != "recovery":
            self.cancel_hold_left = 0
            return recovery
        return normal
