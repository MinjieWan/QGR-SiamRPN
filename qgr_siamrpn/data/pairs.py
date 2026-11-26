from __future__ import annotations

import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..utils.anchors import ANTIUAV410_ANCHORS, center_iou, encode_boxes, make_anchors
from .sequences import context_size, crop_square, load_sequences, read_ir


class BasePairDataset(Dataset):
    exemplar_size = 127
    instance_size = 255
    search_context_size = 255
    score_size = 25
    stride = 8

    def __init__(
        self,
        split_dir,
        training: bool = True,
        samples_per_sequence: int = 64,
        frame_range: int = 200,
        negative_probability: float = 0.12,
        anchor_wh=ANTIUAV410_ANCHORS,
        dataset: str = "auto",
        seed: int = 0,
    ) -> None:
        self.sequences = load_sequences(split_dir, dataset=dataset)
        self.training = bool(training)
        self.samples_per_sequence = int(samples_per_sequence if training else min(samples_per_sequence, 16))
        self.frame_range = int(frame_range)
        self.negative_probability = float(negative_probability if training else 0.0)
        anchor_scale = self.instance_size / self.search_context_size
        scaled_anchor_wh = np.asarray(anchor_wh, dtype=np.float32) * anchor_scale
        self.anchors = make_anchors(scaled_anchor_wh, score_size=self.score_size, stride=self.stride)
        self.seed = int(seed)
        self.epoch = 0
        self.visible = [np.flatnonzero(sequence.exists) for sequence in self.sequences]
        self.absent = [np.flatnonzero(~sequence.exists) for sequence in self.sequences]
        self.background_frames = [
            (sequence_id, int(frame))
            for sequence_id, frames in enumerate(self.absent)
            for frame in frames
        ]
        if self.training and self.negative_probability > 0 and not self.background_frames:
            raise ValueError("Training split has no target-absent frames for background negative pairs")

    def __len__(self) -> int:
        return len(self.sequences) * self.samples_per_sequence

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _rng(self, index: int):
        if self.training:
            return np.random.default_rng(random.randrange(2**32))
        return np.random.default_rng(self.seed + 1000003 * self.epoch + index)

    def _positive_pair(self, sequence_id: int, rng):
        valid = self.visible[sequence_id]
        z = int(rng.choice(valid))
        candidates = valid[np.abs(valid - z) <= self.frame_range]
        if len(candidates) == 0:
            return z, z
        draw = rng.random()
        limit = 30 if draw < 0.70 else (100 if draw < 0.90 else self.frame_range)
        candidates = candidates[np.abs(candidates - z) <= limit]
        return z, int(rng.choice(candidates))

    def _negative_search(self, sequence_id: int, rng):
        selected = int(rng.integers(len(self.background_frames)))
        background_sequence, frame = self.background_frames[selected]
        return background_sequence, frame, None

    @staticmethod
    def _augment(image: np.ndarray, rng) -> np.ndarray:
        image = image.astype(np.float32) / 255.0
        if rng.random() < 0.8:
            gamma = rng.uniform(0.75, 1.35)
            image = np.power(np.clip(image, 0, 1), gamma)
        if rng.random() < 0.8:
            image = image * rng.uniform(0.85, 1.15) + rng.uniform(-0.08, 0.08)
        if rng.random() < 0.20:
            image = cv2.GaussianBlur(image, (3, 3), rng.uniform(0.1, 1.0))
        if rng.random() < 0.35:
            image += rng.normal(0, rng.uniform(0.005, 0.025), image.shape).astype(np.float32)
        return np.clip(image, 0, 1)

    @staticmethod
    def _tensor(image: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(np.ascontiguousarray(image)).float().unsqueeze(0).repeat(3, 1, 1)
        mean = tensor.new_tensor((0.485, 0.456, 0.406))[:, None, None]
        std = tensor.new_tensor((0.229, 0.224, 0.225))[:, None, None]
        return (tensor - mean) / std

    def _positive_crop_center(self, sequence, z_index, x_index, target_center, search_size, rng):
        if not self.training:
            return target_center.copy()
        shift_limit = 0.32 if rng.random() < 0.25 else 0.16
        shift = rng.uniform(-shift_limit, shift_limit, 2) * search_size
        return target_center + shift

    def _positive_search_context(self, sequence, z_index, x_index, template_context: float) -> float:
        return template_context

    def __getitem__(self, index: int):
        sequence_id = index // self.samples_per_sequence
        sequence = self.sequences[sequence_id]
        rng = self._rng(index)
        z_index, x_index = self._positive_pair(sequence_id, rng)
        z_box = sequence.boxes[z_index]
        z_image = read_ir(sequence.images[z_index])
        z_center = z_box[:2] + z_box[2:] / 2
        s_z = context_size(z_box)
        z_patch, _ = crop_square(z_image, z_center, s_z, self.exemplar_size)

        negative = self.training and rng.random() < self.negative_probability
        if negative:
            x_sequence_id, x_index, object_box = self._negative_search(sequence_id, rng)
            x_sequence = self.sequences[x_sequence_id]
            x_image = read_ir(x_sequence.images[x_index])
            if object_box is not None:
                x_center = object_box[:2] + object_box[2:] / 2
            else:
                x_center = np.array((rng.uniform(0, x_image.shape[1]), rng.uniform(0, x_image.shape[0])))
            x_center += rng.uniform(-0.15, 0.15, 2) * s_z
            x_patch, _ = crop_square(
                x_image,
                x_center,
                s_z * self.search_context_size / self.exemplar_size,
                self.instance_size,
            )
            labels = np.zeros(len(self.anchors), dtype=np.int64)
            regression = np.zeros((len(self.anchors), 4), dtype=np.float32)
        else:
            x_box = sequence.boxes[x_index]
            x_image = read_ir(sequence.images[x_index])
            target_center = x_box[:2] + x_box[2:] / 2
            search_context = self._positive_search_context(sequence, z_index, x_index, s_z)
            search_size = search_context * self.search_context_size / self.exemplar_size
            scale_jitter = np.exp(rng.normal(0, 0.12)) if self.training else 1.0
            search_size *= scale_jitter
            crop_center = self._positive_crop_center(
                sequence, z_index, x_index, target_center, search_size, rng
            )
            x_patch, scale = crop_square(x_image, crop_center, search_size, self.instance_size)
            target = np.array(
                (
                    (target_center[0] - crop_center[0]) * scale,
                    (target_center[1] - crop_center[1]) * scale,
                    x_box[2] * scale,
                    x_box[3] * scale,
                ),
                dtype=np.float32,
            )
            iou = center_iou(self.anchors, target)
            labels = np.full(len(self.anchors), -1, dtype=np.int64)
            labels[iou < 0.30] = 0
            positive = np.flatnonzero(iou >= 0.60)
            if len(positive) == 0:
                positive = np.asarray([int(np.argmax(iou))])
            if len(positive) > 32:
                positive = positive[np.argsort(iou[positive])[-32:]]
            labels[positive] = 1
            regression = encode_boxes(self.anchors, target)

        if self.training:
            z_patch, x_patch = self._augment(z_patch, rng), self._augment(x_patch, rng)
        else:
            z_patch, x_patch = z_patch.astype(np.float32) / 255.0, x_patch.astype(np.float32) / 255.0
        return self._tensor(z_patch), self._tensor(x_patch), torch.from_numpy(regression), torch.from_numpy(labels)


class QualityPairDataset(BasePairDataset):
    def _positive_search_context(self, sequence, z_index, x_index, template_context: float) -> float:
        return 2.0 * template_context

    def _positive_crop_center(self, sequence, z_index, x_index, target_center, search_size, rng):
        return target_center + rng.uniform(-0.38, 0.38, 2) * search_size


class QualityValPairDataset(QualityPairDataset):
    def _rng(self, index: int):
        return np.random.default_rng(self.seed + 1000003 * self.epoch + index)

    @staticmethod
    def _augment(image: np.ndarray, rng) -> np.ndarray:
        return image.astype(np.float32) / 255.0
