from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qgr_siamrpn.data.pairs import QualityPairDataset, QualityValPairDataset
from qgr_siamrpn.data.sequences import detect_dataset_format
from qgr_siamrpn.models import QGRSiamRPN
from qgr_siamrpn.utils.anchors import ANTIUAV410_ANCHORS, make_anchors
from qgr_siamrpn.utils.checkpoint import load_checkpoint
from qgr_siamrpn.utils.losses import compute_quality_targets, sampled_quality_loss


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default=os.environ.get("QGR_DATA_ROOT", ""),
        required="QGR_DATA_ROOT" not in os.environ,
        help="Dataset root containing train/ and val/ subdirectories",
    )
    parser.add_argument("--dataset", choices=("auto", "antiuav410", "cst_antiuav"), default="auto")
    parser.add_argument("--base", required=True, help="Path to Stage-1 BaseSiamRPN checkpoint")
    parser.add_argument("--output", default=str(ROOT / "runs" / "quality"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--samples-per-sequence", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    return parser.parse_args()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def worker_seed(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    cv2.setNumThreads(0)
    torch.set_num_threads(1)


def reshape_outputs(loc: torch.Tensor, cls: torch.Tensor):
    batch = loc.size(0)
    return (
        loc.reshape(batch, 4, -1).permute(0, 2, 1).contiguous(),
        cls.reshape(batch, 2, -1).permute(0, 2, 1).contiguous(),
    )


def run_epoch(model, loader, anchors, optimizer, device, training: bool, limit: int = 0) -> dict:
    model.eval()
    model.quality_head.train(training)
    totals = np.zeros(5, dtype=np.float64)
    batches = 0
    progress = tqdm(
        loader,
        total=min(len(loader), limit) if limit else len(loader),
        desc="Train Quality" if training else "Val Quality",
        unit="batch",
        dynamic_ncols=True,
    )
    for template, search, regression, labels in progress:
        if limit and batches >= limit:
            break
        template, search = template.to(device), search.to(device)
        regression, labels = regression.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        amp_ctx = torch.cuda.amp.autocast() if device.type == "cuda" else nullcontext()
        with torch.set_grad_enabled(training), amp_ctx:
            loc, cls, quality_logits = model.forward_quality(template, search)
            pred_reg, pred_cls = reshape_outputs(loc, cls)
            quality_logits = quality_logits.reshape(quality_logits.size(0), -1)
            quality_target = compute_quality_targets(pred_reg.detach(), regression, labels, anchors)
            loss = sampled_quality_loss(quality_logits, quality_target)
        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.quality_head.parameters(), 10.0)
            optimizer.step()
        with torch.no_grad():
            cls_score = torch.softmax(pred_cls, dim=-1)[..., 1]
            quality_score = torch.sigmoid(quality_logits)
            raw_iou = quality_target.gather(1, cls_score.argmax(1, keepdim=True)).squeeze(1)
            joint_iou = quality_target.gather(1, (cls_score * quality_score).argmax(1, keepdim=True)).squeeze(1)
            totals += (
                loss.item(),
                raw_iou.sum().item(),
                joint_iou.sum().item(),
                (raw_iou >= 0.5).sum().item(),
                (joint_iou >= 0.5).sum().item(),
            )
            batches += 1
            progress.set_postfix(
                loss=f"{totals[0] / batches:.4f}",
                joint_good=f"{totals[4] / (batches * labels.size(0)):.3f}",
                refresh=False,
            )
    progress.close()
    examples = batches * loader.batch_size
    return {
        "loss": totals[0] / max(batches, 1),
        "raw_top1_mean_iou": totals[1] / max(examples, 1),
        "joint_top1_mean_iou": totals[2] / max(examples, 1),
        "raw_top1_good_rate": totals[3] / max(examples, 1),
        "joint_top1_good_rate": totals[4] / max(examples, 1),
    }


def main() -> int:
    args = parse_args()
    seed_all(args.seed)
    device = torch.device(args.device)
    root = Path(args.data_root).resolve()
    fmt = detect_dataset_format(root / "train") if args.dataset == "auto" else args.dataset
    samples = args.samples_per_sequence or (100 if fmt == "cst_antiuav" else 64)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if not args.smoke and any((output / name).exists() for name in ("best.pth", "train_log.csv")):
        raise FileExistsError(f"Quality training outputs already exist in {output}")

    model = QGRSiamRPN()
    load_checkpoint(model, args.base, device="cpu", strict=True)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.quality_head.parameters():
        parameter.requires_grad = True
    model.to(device)

    train_set = QualityPairDataset(root / "train", True, samples, 200, 0.12, dataset=fmt, seed=args.seed)
    val_set = QualityValPairDataset(root / "val", True, 16, 200, 0.0, dataset=fmt, seed=args.seed)

    common = dict(num_workers=args.workers, pin_memory=False, worker_init_fn=worker_seed)
    if args.workers:
        common["prefetch_factor"] = 1
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True, generator=generator, **common)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, **common)

    anchors = torch.as_tensor(make_anchors(ANTIUAV410_ANCHORS), device=device)
    optimizer = torch.optim.AdamW(model.quality_head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-5)

    log_path = output / "train_log.csv"
    fields = [
        "epoch",
        "train_loss",
        "val_loss",
        "raw_top1_mean_iou",
        "joint_top1_mean_iou",
        "raw_top1_good_rate",
        "joint_top1_good_rate",
    ]
    with log_path.open("w", newline="", encoding="utf-8") as stream:
        csv.DictWriter(stream, fieldnames=fields).writeheader()

    best = -1.0
    epochs = 1 if args.smoke else args.epochs
    for epoch in range(1, epochs + 1):
        train_set.set_epoch(epoch - 1)
        val_set.set_epoch(0)
        train_metrics = run_epoch(
            model, train_loader, anchors, optimizer, device, True, args.max_train_batches or (1 if args.smoke else 0)
        )
        val_metrics = run_epoch(
            model, val_loader, anchors, None, device, False, args.max_val_batches or (1 if args.smoke else 0)
        )
        scheduler.step()
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            **{key: val_metrics[key] for key in fields[3:]},
        }
        with log_path.open("a", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=fields).writerow(row)
        improved = bool(val_metrics["joint_top1_mean_iou"] > best)
        if improved and not args.smoke:
            best = val_metrics["joint_top1_mean_iou"]
            torch.save(
                {
                    "epoch": epoch,
                    "architecture": model.architecture,
                    "model_state_dict": model.state_dict(),
                    "selection_metric": "recovery_pair_val_joint_top1_mean_iou",
                    "quality_metrics": val_metrics,
                },
                output / "best.pth",
            )
        print(json.dumps({"epoch": epoch, **val_metrics, "best": best, "improved": improved}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
