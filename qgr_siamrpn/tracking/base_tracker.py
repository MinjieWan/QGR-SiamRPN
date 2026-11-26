from __future__ import annotations

import numpy as np
import torch

from ..data.sequences import context_size, crop_square
from ..utils.anchors import ANTIUAV410_ANCHORS, decode_boxes, make_anchors

_inference_mode = getattr(torch, "inference_mode", torch.no_grad)


class BaseSiamRPNTracker:
    def __init__(
        self,
        model,
        device,
        penalty_k: float = 0.04,
        window_influence: float = 0.32,
        lr: float = 0.35,
        search_factors=(1.0,),
        batch_normal: bool = True,
    ) -> None:
        self.model = model
        self.device = device
        self.penalty_k = float(penalty_k)
        self.window_influence = float(window_influence)
        self.update_lr = float(lr)
        self.search_factors = tuple(float(f) for f in search_factors)
        self.batch_normal = bool(batch_normal)
        self.search_context_size = int(getattr(model, "search_context_size", model.instance_size))
        anchor_scale = model.instance_size / self.search_context_size
        anchor_wh = np.asarray(ANTIUAV410_ANCHORS, dtype=np.float32) * anchor_scale
        self.anchors = make_anchors(anchor_wh, score_size=model.score_size, stride=model.stride)
        window = np.outer(np.hanning(model.score_size), np.hanning(model.score_size)).reshape(-1)
        self.window = np.tile(window, model.anchor_num).astype(np.float32)
        self.state = "tracking"
        self.last_search_factor = self.search_factors[0]

    def _tensor(self, patch: np.ndarray, device) -> torch.Tensor:
        if hasattr(self.model, "preprocess_patch"):
            return self.model.preprocess_patch(patch, device)
        tensor = torch.from_numpy(patch.astype(np.float32) / 255.0).to(device)[None, None].repeat(1, 3, 1, 1)
        mean = tensor.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
        std = tensor.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
        return (tensor - mean) / std

    def initialize(self, image: np.ndarray, box) -> None:
        box = np.asarray(box, dtype=np.float32)
        self.center = box[:2] + box[2:] / 2
        self.size = box[2:].copy()
        self.channel_average = int(np.median(image))
        self.s_z = context_size(box)
        exemplar, _ = crop_square(image, self.center, self.s_z, self.model.exemplar_size, self.channel_average)
        with _inference_mode():
            self.model.template(self._tensor(exemplar, self.device))
        self.state = "tracking"
        self.last_search_factor = self.search_factors[0]

    @staticmethod
    def _change(value):
        return np.maximum(value, 1.0 / np.maximum(value, 1e-6))

    @staticmethod
    def _padded_size(width, height):
        margin = 0.5 * (width + height)
        return np.sqrt((width + margin) * (height + margin))

    def _score_normal_response(self, delta: np.ndarray, score: np.ndarray, scale: float, ranking: str = "penalized"):
        boxes = decode_boxes(self.anchors, delta)
        target_size = self.size * scale
        scale_penalty = self._change(
            self._padded_size(boxes[:, 2], boxes[:, 3])
            / self._padded_size(target_size[0], target_size[1])
        )
        ratio_penalty = self._change((target_size[0] / target_size[1]) / (boxes[:, 2] / boxes[:, 3]))
        penalty = np.exp(-(scale_penalty * ratio_penalty - 1.0) * self.penalty_k)
        ranked = penalty * score
        ranked = ranked * (1.0 - self.window_influence) + self.window * self.window_influence
        if ranking == "penalized":
            selection = ranked
        elif ranking == "score":
            selection = score
        else:
            raise ValueError(f"Unknown candidate ranking: {ranking}")
        best = int(np.argmax(selection))
        predicted = boxes[best]
        learning_rate = penalty[best] * score[best] * self.update_lr
        return predicted, scale, learning_rate, float(score[best]), float(selection[best])

    def _candidate(self, image: np.ndarray, search_factor: float = 1.0, ranking: str = "penalized"):
        search_size = self.s_z * self.search_context_size / self.model.exemplar_size * search_factor
        search, scale = crop_square(image, self.center, search_size, self.model.instance_size, self.channel_average)
        with _inference_mode():
            loc, cls = self.model(self._tensor(search, self.device))
            score = torch.softmax(cls.reshape(1, 2, -1).permute(0, 2, 1), dim=2)[0, :, 1].cpu().numpy()
            delta = loc.reshape(1, 4, -1).permute(0, 2, 1)[0].cpu().numpy()
        return self._score_normal_response(delta, score, scale, ranking=ranking)

    def _batched_candidates(self, image: np.ndarray):
        patches, scales = [], []
        for factor in self.search_factors:
            side = self.s_z * self.search_context_size / self.model.exemplar_size * factor
            patch, scale = crop_square(
                image, self.center, side, self.model.instance_size, self.channel_average
            )
            patches.append(self._tensor(patch, self.device))
            scales.append(scale)
        with _inference_mode():
            loc, cls = self.model(torch.cat(patches, dim=0))
            scores = torch.softmax(cls.reshape(len(patches), 2, -1).permute(0, 2, 1), dim=2)[:, :, 1].cpu().numpy()
            deltas = loc.reshape(len(patches), 4, -1).permute(0, 2, 1).cpu().numpy()
        return [
            self._score_normal_response(delta, score, scale, ranking="penalized")
            for score, delta, scale in zip(scores, deltas, scales)
        ]

    def _track_normal(self, image: np.ndarray):
        if self.batch_normal and len(self.search_factors) > 1:
            candidates = self._batched_candidates(image)
        else:
            candidates = [self._candidate(image, factor) for factor in self.search_factors]
        best = max(range(len(candidates)), key=lambda index: candidates[index][4])
        self.last_search_factor = self.search_factors[best]
        return self._commit(image, candidates[best])

    def track(self, image: np.ndarray):
        return self._track_normal(image)

    def _commit(self, image: np.ndarray, candidate):
        predicted, scale, learning_rate, score, _ = candidate
        self.center += predicted[:2] / scale
        candidate_size = predicted[2:] / scale
        self.size = self.size * (1.0 - learning_rate) + candidate_size * learning_rate
        self.center[0] = np.clip(self.center[0], 0, image.shape[1] - 1)
        self.center[1] = np.clip(self.center[1], 0, image.shape[0] - 1)
        self.size = np.clip(self.size, 2, (image.shape[1], image.shape[0]))
        self.s_z = context_size((0, 0, self.size[0], self.size[1]))
        box = [self.center[0] - self.size[0] / 2, self.center[1] - self.size[1] / 2, *self.size]
        return np.asarray(box, dtype=np.float32), score
