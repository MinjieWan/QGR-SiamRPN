from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from contextlib import nullcontext
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qgr_siamrpn.data.pairs import BasePairDataset
from qgr_siamrpn.data.sequences import detect_dataset_format, load_sequences, read_ir
from qgr_siamrpn.models import BaseSiamRPN
from qgr_siamrpn.tracking import BaseSiamRPNTracker
from qgr_siamrpn.utils.checkpoint import load_checkpoint
from qgr_siamrpn.utils.losses import balanced_classification_loss, regression_loss
from qgr_siamrpn.utils.metrics import compute_ope_metrics, iou_xywh


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default=os.environ.get("QGR_DATA_ROOT", ""),
        required="QGR_DATA_ROOT" not in os.environ,
        help="Dataset root containing train/ and val/ subdirectories",
    )
    parser.add_argument("--dataset", choices=("auto", "antiuav410", "cst_antiuav"), default="auto")
    parser.add_argument("--output", default=str(ROOT / "runs" / "base"))
    parser.add_argument("--resume", default="", help="Path to .resume.pth to continue interrupted training")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--samples-per-sequence",
        type=int,
        default=0,
        help="Pairs per sequence per epoch (0 = auto: 64 for Anti-UAV410, 100 for CST-AntiUAV)",
    )
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--backbone-lr-mult", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--cls-weight", type=float, default=1.0)
    parser.add_argument("--reg-weight", type=float, default=5.0)
    parser.add_argument("--frame-range", type=int, default=200)
    parser.add_argument("--negative-probability", type=float, default=0.12)
    parser.add_argument("--ope-epochs", default="5,10,15,20,25,30,35,40,45,50")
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


def set_training_policy(model: BaseSiamRPN, epoch: int, warmup_epochs: int) -> bool:
    fine_tune = epoch >= warmup_epochs
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False
    if fine_tune:
        for block in model.backbone.features[7:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
    model.backbone.eval()
    return fine_tune


def run_epoch(
    model, loader, optimizer, device, scaler, training: bool,
    max_batches: int = 0, epoch: int = 0, total_epochs: int = 0,
    cls_weight: float = 1.0, reg_weight: float = 5.0,
):
    model.train(training)
    model.backbone.eval()
    totals = np.zeros(3, dtype=np.float64)
    batches = 0
    total_batches = min(len(loader), max_batches) if max_batches else len(loader)
    epoch_loader = islice(loader, max_batches) if max_batches else loader
    phase = "Train" if training else "Val"
    progress = tqdm(
        epoch_loader,
        total=total_batches,
        desc=f"{phase} {epoch}/{total_epochs}",
        unit="batch",
        dynamic_ncols=True,
    )
    for template, search, reg_target, labels in progress:
        template, search = template.to(device), search.to(device)
        reg_target, labels = reg_target.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        amp_context = (
            torch.cuda.amp.autocast(enabled=scaler.is_enabled())
            if device.type == "cuda"
            else nullcontext()
        )
        with torch.set_grad_enabled(training), amp_context:
            pred_reg, pred_cls = reshape_outputs(*model(template, search))
            cls_loss = balanced_classification_loss(pred_cls, labels)
            reg_loss = regression_loss(pred_reg, reg_target, labels)
            loss = cls_weight * cls_loss + reg_weight * reg_loss
        if training:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
        totals += (loss.item(), cls_loss.item(), reg_loss.item())
        batches += 1
        averages = totals / batches
        progress.set_postfix(
            loss=f"{averages[0]:.4f}", cls=f"{averages[1]:.4f}", reg=f"{averages[2]:.4f}", refresh=False
        )
    progress.close()
    if batches == 0:
        raise RuntimeError("DataLoader produced no batches")
    return totals / batches


def run_online_val(model, sequences, device, epoch: int, total_epochs: int) -> dict:
    model.eval()
    all_iou, all_error, failure_lengths = [], [], []
    progress = tqdm(sequences, desc=f"Val OPE {epoch}/{total_epochs}", unit="seq", dynamic_ncols=True)
    for sequence in progress:
        first = int(np.flatnonzero(sequence.exists)[0])
        tracker = BaseSiamRPNTracker(model, device, search_factors=(1.0,), batch_normal=False)
        tracker.initialize(read_ir(sequence.images[first]), sequence.boxes[first])
        low_run = 0
        seq_ious = []
        for frame_id in range(first + 1, len(sequence.images)):
            prediction, _ = tracker.track(read_ir(sequence.images[frame_id]))
            if sequence.exists[frame_id]:
                truth = sequence.boxes[frame_id]
                overlap = iou_xywh(prediction, truth)
                pred_center = prediction[:2] + prediction[2:] / 2
                true_center = truth[:2] + truth[2:] / 2
                all_iou.append(overlap)
                seq_ious.append(overlap)
                all_error.append(float(np.linalg.norm(pred_center - true_center)))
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
        progress.set_postfix(iou=f"{np.mean(seq_ious) if seq_ious else 0.0:.3f}", refresh=False)
    progress.close()
    return compute_ope_metrics(all_iou, all_error, failure_lengths)


def atomic_save(payload: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def make_payload(epoch, model, optimizer, scheduler, best_loss, best_auc, args, ope_metrics=None, pair_metrics=None):
    return {
        "epoch": epoch,
        "architecture": model.architecture,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_loss": best_loss,
        "best_val_auc": best_auc,
        "ope_metrics": ope_metrics,
        "pair_metrics": pair_metrics,
        "config": vars(args),
    }


def main() -> int:
    args = parse_args()
    if any(not math.isfinite(v) or v <= 0 for v in (args.cls_weight, args.reg_weight)):
        raise ValueError("--cls-weight and --reg-weight must be finite and positive")
    if not 0 <= args.negative_probability < 1:
        raise ValueError("--negative-probability must be in [0, 1)")

    root = Path(args.data_root).resolve()
    fmt = detect_dataset_format(root / "train") if args.dataset == "auto" else args.dataset
    samples = args.samples_per_sequence or (100 if fmt == "cst_antiuav" else 64)
    seed_all(args.seed)

    ope_epochs = {int(v.strip()) for v in args.ope_epochs.split(",") if v.strip()}
    device = torch.device(args.device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume and not args.smoke and any((output / n).exists() for n in ("best.pth", "train_log.csv")):
        raise FileExistsError(f"Training outputs already exist in {output}; pass --resume or pick a clean folder")

    train_set = BasePairDataset(
        root / "train", True, samples, args.frame_range, args.negative_probability, dataset=fmt, seed=args.seed
    )
    val_set = BasePairDataset(
        root / "val", False, min(samples, 16), args.frame_range, 0.0, dataset=fmt, seed=args.seed
    )
    ope_sequences = load_sequences(root / "val", dataset=fmt)

    common = dict(num_workers=args.workers, pin_memory=False, worker_init_fn=worker_seed)
    if args.workers:
        common["prefetch_factor"] = 1
    val_common = {**common, "num_workers": 0}
    val_common.pop("prefetch_factor", None)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True, generator=generator, **common)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, **val_common)

    model = BaseSiamRPN(pretrained_backbone=not args.resume).to(device)

    parameters = [
        {"params": model.backbone.parameters(), "lr": args.lr * args.backbone_lr_mult, "name": "backbone"},
        {"params": [p for name, p in model.named_parameters() if not name.startswith("backbone.")], "lr": args.lr, "name": "rpn"},
    ]
    optimizer = torch.optim.SGD(parameters, momentum=0.9, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.01)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    start_epoch, best_loss, best_auc = 0, float("inf"), float("-inf")
    if args.resume:
        ckpt = load_checkpoint(model, args.resume, device=device, strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"])
        best_loss = float(ckpt.get("best_val_loss", best_loss))
        best_auc = float(ckpt.get("best_val_auc", best_auc))

    log_path = output / "train_log.csv"
    header = ["epoch", "train_loss", "train_cls", "train_reg", "val_loss", "val_cls", "val_reg", "backbone_active", "online_val_auc"]
    if not log_path.exists():
        with log_path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(header)

    epochs = min(args.epochs, 1) if args.smoke else args.epochs
    max_train = args.max_train_batches or (2 if args.smoke else 0)
    max_val = args.max_val_batches or (1 if args.smoke else 0)
    records = {}

    for epoch in range(start_epoch, epochs):
        train_set.set_epoch(epoch)
        backbone_active = set_training_policy(model, epoch, args.warmup_epochs)
        train_metrics = run_epoch(
            model, train_loader, optimizer, device, scaler, True, max_train, epoch + 1, epochs, args.cls_weight, args.reg_weight
        )
        val_metrics = run_epoch(
            model, val_loader, optimizer, device, scaler, False, max_val, epoch + 1, epochs, args.cls_weight, args.reg_weight
        )
        scheduler.step()
        current_epoch = epoch + 1
        pair_info = {"loss": float(val_metrics[0]), "cls": float(val_metrics[1]), "reg": float(val_metrics[2])}
        payload = make_payload(current_epoch, model, optimizer, scheduler, min(best_loss, pair_info["loss"]), best_auc, args, pair_metrics=pair_info)

        if not args.smoke and pair_info["loss"] < best_loss:
            best_loss = pair_info["loss"]
            atomic_save({**payload, "selection_metric": "pair_val_loss"}, output / "best_loss.pth")

        ope_metrics = None
        if not args.smoke and current_epoch in ope_epochs:
            ope_metrics = run_online_val(model, ope_sequences, device, current_epoch, epochs)
            records[current_epoch] = {"epoch": current_epoch, "sources": ["every_5_epochs"], "metrics": ope_metrics}
            if ope_metrics["success_auc"] > best_auc:
                best_auc = ope_metrics["success_auc"]
                atomic_save({**payload, "best_val_auc": best_auc, "ope_metrics": ope_metrics, "selection_metric": "val_success_auc"}, output / "best.pth")

        if not args.smoke:
            atomic_save(payload, output / ".resume.pth")
        else:
            atomic_save(payload, output / "smoke.pth")

        with log_path.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow([current_epoch, *train_metrics, *val_metrics, int(backbone_active), "" if ope_metrics is None else ope_metrics["success_auc"]])

    if not args.smoke and (output / "best_loss.pth").is_file():
        loss_ckpt = load_checkpoint(model, output / "best_loss.pth", device=device, strict=True)
        e_loss = int(loss_ckpt["epoch"])
        if e_loss not in records:
            m_loss = run_online_val(model, ope_sequences, device, e_loss, epochs)
            records[e_loss] = {"epoch": e_loss, "sources": ["minimum_pair_val_loss"], "metrics": m_loss}
            if m_loss["success_auc"] > best_auc:
                best_auc = m_loss["success_auc"]
                atomic_save({**loss_ckpt, "best_val_auc": best_auc, "ope_metrics": m_loss, "selection_metric": "val_success_auc"}, output / "best.pth")
        (output / "selection.json").write_text(json.dumps({"best_val_auc": best_auc, "candidates": [records[k] for k in sorted(records)]}, indent=2), encoding="utf-8")
        if (output / ".resume.pth").is_file():
            (output / ".resume.pth").unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
