from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class SequenceRecord:
    name: str
    images: List[Path]
    boxes: np.ndarray
    exists: np.ndarray
    attributes: Dict[str, np.ndarray]


def _read_groundtruth(path: Path) -> np.ndarray:
    boxes = []
    for line in path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        fields = line.replace("\t", ",").replace(" ", ",").split(",")
        try:
            values = [float(value) for value in fields if value]
        except ValueError:
            values = []
        boxes.append(values[:4] if len(values) >= 4 else [0, 0, 0, 0])
    return np.asarray(boxes, dtype=np.float32)


def detect_dataset_format(split_dir: str | Path) -> str:
    split_dir = Path(split_dir)
    for label_path in sorted(split_dir.glob("*/IR_label.json")):
        label = json.loads(label_path.read_text(encoding="utf-8-sig"))
        if "gt_rect" in label:
            return "antiuav410"
        if "gt" in label:
            return "cst_antiuav"
    if any(split_dir.glob("*/groundtruth.txt")):
        return "antiuav410"
    raise FileNotFoundError(f"No recognized IR_label.json or groundtruth.txt found in {split_dir}")


def load_sequences(split_dir: str | Path, dataset: str = "auto") -> List[SequenceRecord]:
    split_dir = Path(split_dir)
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Dataset split directory not found: {split_dir}")
    fmt = detect_dataset_format(split_dir) if dataset == "auto" else dataset.lower()
    records: List[SequenceRecord] = []

    for sequence_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
        image_dir = sequence_dir / "img" if (sequence_dir / "img").is_dir() else sequence_dir
        images = sorted(
            (path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda path: path.name,
        )
        label_path = sequence_dir / "IR_label.json"
        attributes: Dict[str, np.ndarray] = {}
        if label_path.is_file():
            label = json.loads(label_path.read_text(encoding="utf-8-sig"))
            box_key = "gt" if fmt in {"cst", "cst_antiuav", "cst-antiuav"} or ("gt" in label and "gt_rect" not in label) else "gt_rect"
            boxes = np.asarray(label.get(box_key, []), dtype=np.float32)
            exists = np.asarray(label.get("exist", []), dtype=np.bool_)
            attributes = {
                key: np.asarray(value, dtype=np.bool_)
                for key, value in label.items()
                if key not in {"gt_rect", "gt", "exist"} and isinstance(value, list)
            }
        elif (sequence_dir / "groundtruth.txt").is_file():
            boxes = _read_groundtruth(sequence_dir / "groundtruth.txt")
            exists = (boxes[:, 2] > 0) & (boxes[:, 3] > 0)
        else:
            continue

        count = min(len(images), len(boxes), len(exists))
        if count < 2 or boxes.ndim != 2 or boxes.shape[1] != 4:
            continue
        boxes, exists, images = boxes[:count], exists[:count], images[:count]
        exists &= np.isfinite(boxes).all(axis=1) & (boxes[:, 2] > 0) & (boxes[:, 3] > 0)
        attributes = {key: value[:count] for key, value in attributes.items() if len(value) >= count}
        if np.any(exists):
            records.append(SequenceRecord(sequence_dir.name, images, boxes, exists, attributes))

    if not records:
        raise ValueError(f"No valid sequences found in {split_dir} (format={fmt})")
    return records


def read_ir(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def crop_square(image: np.ndarray, center, source_size: float, output_size: int, pad_value=None):
    source_size = max(2.0, float(source_size))
    half = (source_size - 1) / 2
    x1, y1 = float(center[0]) - half, float(center[1]) - half
    x2, y2 = x1 + source_size - 1, y1 + source_size - 1
    left, top = max(0, int(np.ceil(-x1))), max(0, int(np.ceil(-y1)))
    right = max(0, int(np.ceil(x2 - image.shape[1] + 1)))
    bottom = max(0, int(np.ceil(y2 - image.shape[0] + 1)))
    if pad_value is None:
        pad_value = int(np.median(image))
    if left or top or right or bottom:
        image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_value)
    x1, y1 = int(round(x1 + left)), int(round(y1 + top))
    size = max(2, int(round(source_size)))
    patch = image[y1 : y1 + size, x1 : x1 + size]
    if patch.size == 0:
        raise ValueError("Empty crop")
    patch = cv2.resize(patch, (output_size, output_size), interpolation=cv2.INTER_LINEAR)
    return patch, output_size / source_size


def context_size(box, context: float = 0.5) -> float:
    width, height = float(box[2]), float(box[3])
    margin = context * (width + height)
    return float(np.sqrt((width + margin) * (height + margin)))
