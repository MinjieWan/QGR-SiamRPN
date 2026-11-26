from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qgr_siamrpn.data.sequences import load_sequences, read_ir
from qgr_siamrpn.models import NoQualityWrapper, QGRSiamRPN
from qgr_siamrpn.tracking import ABLATION_PRESETS, QGRTracker, get_tracker_config
from qgr_siamrpn.utils.checkpoint import count_parameters, fp32_storage_mb, load_checkpoint
from qgr_siamrpn.utils.metrics import compute_ope_metrics, iou_xywh


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default=os.environ.get("QGR_DATA_ROOT", ""),
        required="QGR_DATA_ROOT" not in os.environ,
        help="Dataset root directory containing split folders (e.g. val/, test/)",
    )
    parser.add_argument("--dataset", choices=("auto", "antiuav410", "cst_antiuav"), default="auto")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--checkpoint", required=True, help="Path to QGR-SiamRPN checkpoint")
    parser.add_argument("--preset", choices=tuple(ABLATION_PRESETS), default="full")
    parser.add_argument("--scales", default="", help="Optional comma-separated search scale factors override")
    parser.add_argument("--serial-normal", action="store_true", help="Disable batched multi-scale normal inference")
    parser.add_argument("--serial-recovery", action="store_true", help="Disable batched recovery tile inference")
    parser.add_argument("--output", default="")
    parser.add_argument("--presence-threshold", type=float, default=0.5)
    parser.add_argument("--max-sequences", type=int, default=0)
    parser.add_argument("--sequence", default="", help="Evaluate a single named sequence")
    parser.add_argument("--max-frames", type=int, default=0, help="Frame limit per sequence (0 evaluates all)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    cfg = get_tracker_config(args.preset)
    if args.scales:
        scales = tuple(float(s.strip()) for s in args.scales.split(",") if s.strip())
        cfg = replace(cfg, search_factors=scales)
    if args.serial_normal:
        cfg = replace(cfg, batch_normal=False)
    if args.serial_recovery:
        cfg = replace(cfg, batch_recovery=False)

    model_cls = QGRSiamRPN if cfg.use_quality_guidance else NoQualityWrapper
    model = model_cls()
    ckpt = load_checkpoint(model, args.checkpoint, device=device, strict=True)
    model.eval()

    sequences = load_sequences(Path(args.data_root) / args.split, dataset=args.dataset)
    if args.sequence:
        sequences = [seq for seq in sequences if seq.name == args.sequence]
        if not sequences:
            raise ValueError(f"Sequence {args.sequence!r} not found in split {args.split!r}")
    if args.max_sequences:
        sequences = sequences[: args.max_sequences]

    output = Path(args.output or (ROOT / "runs" / f"eval_{args.split}_{args.preset}"))
    output.mkdir(parents=True, exist_ok=True)

    rows, all_iou, all_error, failure_lengths = [], [], [], []
    presence_correct, presence_total = 0, 0
    tracking_seconds, tracking_frames = 0.0, 0

    for seq_idx, sequence in enumerate(sequences, 1):
        first = int(np.flatnonzero(sequence.exists)[0])
        tracker = QGRTracker(model, device, config=cfg)
        tracker.initialize(read_ir(sequence.images[first]), sequence.boxes[first])

        predictions = [np.zeros(4, dtype=np.float32) for _ in sequence.images]
        scores = [0.0] * len(sequence.images)
        predictions[first] = sequence.boxes[first].copy()
        scores[first] = 1.0

        seq_iou, seq_error, low_run = [], [], 0
        end = min(len(sequence.images), first + 1 + args.max_frames) if args.max_frames else len(sequence.images)
        for frame_id in range(first + 1, end):
            image = read_ir(sequence.images[frame_id])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            prediction, score = tracker.track(image)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            tracking_seconds += time.perf_counter() - started
            tracking_frames += 1

            predictions[frame_id], scores[frame_id] = prediction, float(score)
            visible = bool(sequence.exists[frame_id])
            presence_correct += int((score >= args.presence_threshold) == visible)
            presence_total += 1

            if visible:
                truth = sequence.boxes[frame_id]
                overlap = iou_xywh(prediction, truth)
                pred_center = prediction[:2] + prediction[2:] / 2
                true_center = truth[:2] + truth[2:] / 2
                error = float(np.linalg.norm(pred_center - true_center))
                seq_iou.append(overlap)
                seq_error.append(error)
                if overlap < 0.1:
                    low_run += 1
                else:
                    if low_run >= 5:
                        failure_lengths.append(low_run)
                    low_run = 0
            else:
                if low_run >= 5:
                    failure_lengths.append(low_run)
                low_run = 0
        if low_run >= 5:
            failure_lengths.append(low_run)

        all_iou.extend(seq_iou)
        all_error.extend(seq_error)
        rows.append(
            {
                "sequence": sequence.name,
                "visible_frames": len(seq_iou),
                "mean_iou": float(np.mean(seq_iou)) if seq_iou else 0.0,
                "precision_20": float(np.mean(np.asarray(seq_error) <= 20.0)) if seq_error else 0.0,
            }
        )
        with (output / f"{sequence.name}.txt").open("w", encoding="utf-8") as stream:
            for box, sc in zip(predictions[:end], scores[:end]):
                stream.write(",".join(f"{val:.4f}" for val in box) + f",{sc:.6f}\n")
        print(f"[{seq_idx}/{len(sequences)}] {sequence.name}: MeanIoU={rows[-1]['mean_iou']:.4f}", flush=True)

    ope = compute_ope_metrics(all_iou, all_error, failure_lengths, presence_correct, presence_total)
    summary = {
        "architecture": model.architecture,
        "parameters": count_parameters(model),
        "fp32_mb": round(fp32_storage_mb(model), 2),
        "preset": args.preset,
        "config": cfg.to_dict(),
        "checkpoint": Path(args.checkpoint).name,
        "checkpoint_epoch": ckpt.get("epoch"),
        "split": args.split,
        "sequences": len(sequences),
        "partial_evaluation": bool(args.sequence or args.max_sequences or args.max_frames),
        "tracking_frames": tracking_frames,
        "tracking_seconds": tracking_seconds,
        "tracking_fps": tracking_frames / max(tracking_seconds, 1e-9),
        "presence_threshold": args.presence_threshold,
        **ope,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output / "sequences.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps({k: v for k, v in summary.items() if k != "success_curve"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
