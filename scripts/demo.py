from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qgr_siamrpn.data.sequences import IMAGE_EXTENSIONS, read_ir
from qgr_siamrpn.models import QGRSiamRPN
from qgr_siamrpn.tracking import ABLATION_PRESETS, QGRTracker, get_tracker_config
from qgr_siamrpn.utils.checkpoint import load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence-dir", required=True, help="Directory of IR frames (and optional IR_label.json)")
    parser.add_argument("--checkpoint", required=True, help="Path to QGR-SiamRPN checkpoint")
    parser.add_argument("--preset", choices=tuple(ABLATION_PRESETS), default="full")
    parser.add_argument("--init-box", default="", help="Optional x,y,w,h initial box override")
    parser.add_argument("--output-video", default="", help="Optional path to save annotated MP4 video")
    parser.add_argument("--output-dir", default="", help="Optional folder to save annotated PNG frames")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def _resolve_sequence(seq_dir: Path, init_box_arg: str):
    img_dir = seq_dir / "img" if (seq_dir / "img").is_dir() else seq_dir
    images = sorted((p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS), key=lambda p: p.name)
    if not images:
        raise FileNotFoundError(f"No images found under {img_dir}")

    gt_boxes, exists = None, None
    label_path = seq_dir / "IR_label.json"
    if label_path.is_file():
        label = json.loads(label_path.read_text(encoding="utf-8-sig"))
        key = "gt_rect" if "gt_rect" in label else "gt"
        gt_boxes = np.asarray(label[key], dtype=np.float32)
        exists = np.asarray(label.get("exist", np.ones(len(gt_boxes), dtype=bool)), dtype=bool)
    elif (seq_dir / "groundtruth.txt").is_file():
        lines = (seq_dir / "groundtruth.txt").read_text(encoding="utf-8-sig").splitlines()
        gt_boxes = np.asarray([[float(v) for v in line.replace("\t", ",").split(",")[:4]] for line in lines if line.strip()], dtype=np.float32)
        exists = (gt_boxes[:, 2] > 0) & (gt_boxes[:, 3] > 0)

    if init_box_arg:
        first_idx = 0
        init_box = np.asarray([float(v) for v in init_box_arg.split(",")], dtype=np.float32)
        if init_box.shape != (4,):
            raise ValueError("--init-box must be x,y,w,h")
    elif gt_boxes is not None:
        valid = np.flatnonzero(exists & (gt_boxes[:, 2] > 0) & (gt_boxes[:, 3] > 0))
        if not len(valid):
            raise ValueError("No valid initial box found in labels")
        first_idx = int(valid[0])
        init_box = gt_boxes[first_idx].copy()
    else:
        raise ValueError("Provide --init-box x,y,w,h or place IR_label.json / groundtruth.txt in --sequence-dir")

    return images, first_idx, init_box, gt_boxes, exists


def _draw_overlay(gray: np.ndarray, pred_box, state: str, score: float, fps: float, gt_box=None):
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if gt_box is not None:
        gx, gy, gw, gh = [int(round(v)) for v in gt_box]
        cv2.rectangle(vis, (gx, gy), (gx + gw, gy + gh), (220, 220, 220), 1)
    px, py, pw, ph = [int(round(v)) for v in pred_box]
    color = (40, 210, 60) if state == "tracking" else (0, 140, 255)
    cv2.rectangle(vis, (px, py), (px + pw, py + ph), color, 2)
    label = f"QGR-SiamRPN [{state.upper()}] score={score:.2f} FPS={fps:.1f}"
    cv2.putText(vis, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return vis


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    cfg = get_tracker_config(args.preset)
    model = QGRSiamRPN()
    load_checkpoint(model, args.checkpoint, device=device, strict=True)
    model.eval()

    images, first_idx, init_box, gt_boxes, exists = _resolve_sequence(Path(args.sequence_dir), args.init_box)
    tracker = QGRTracker(model, device, config=cfg)
    first_img = read_ir(images[first_idx])
    tracker.initialize(first_img, init_box)

    writer = None
    if args.output_video:
        out_vid = Path(args.output_video)
        out_vid.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_vid), fourcc, 25.0, (first_img.shape[1], first_img.shape[0]))
    out_dir = Path(args.output_dir) if args.output_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    end = min(len(images), first_idx + 1 + args.max_frames) if args.max_frames else len(images)
    total_time = 0.0
    for idx in range(first_idx + 1, end):
        img = read_ir(images[idx])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        box, score = tracker.track(img)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        total_time += dt
        fps = 1.0 / max(dt, 1e-6)
        gt = gt_boxes[idx] if gt_boxes is not None and exists[idx] else None
        if writer is not None or out_dir is not None:
            vis = _draw_overlay(img, box, tracker.state, score, fps, gt_box=gt)
            if writer is not None:
                writer.write(vis)
            if out_dir is not None:
                cv2.imencode(".png", vis)[1].tofile(str(out_dir / f"{idx:06d}.png"))

    if writer is not None:
        writer.release()
    tracked = max(1, end - (first_idx + 1))
    print(f"Tracked {tracked} frames cleanly at {tracked / max(total_time, 1e-9):.2f} FPS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
