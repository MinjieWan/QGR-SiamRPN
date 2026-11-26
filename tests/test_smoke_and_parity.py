from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qgr_siamrpn.models import BaseSiamRPN, NoQualityWrapper, QGRSiamRPN
from qgr_siamrpn.tracking import QGRTracker, get_tracker_config
from qgr_siamrpn.utils.anchors import ANTIUAV410_ANCHORS, make_anchors
from qgr_siamrpn.utils.checkpoint import count_parameters, fp32_storage_mb, load_checkpoint
from qgr_siamrpn.utils.losses import (
    balanced_classification_loss,
    compute_quality_targets,
    regression_loss,
    sampled_quality_loss,
)
from qgr_siamrpn.utils.metrics import compute_ope_metrics


def test_model_param_count_and_forward():
    model = QGRSiamRPN()
    params = count_parameters(model)
    size_mb = fp32_storage_mb(model)
    assert params == 4316771, f"Expected 4316771 params, got {params}"
    assert abs(size_mb - 17.35) < 0.05, f"Expected ~17.35 MB FP32, got {size_mb:.4f} MB"

    model.eval()
    z = torch.randn(2, 3, 127, 127)
    x = torch.randn(2, 3, 255, 255)
    with torch.no_grad():
        loc, cls = model(z, x)
        loc_q, cls_q, qual = model.forward_quality(z, x)
    assert loc.shape == (2, 20, 25, 25)
    assert cls.shape == (2, 10, 25, 25)
    assert loc_q.shape == (2, 20, 25, 25)
    assert cls_q.shape == (2, 10, 25, 25)
    assert qual.shape == (2, 5, 25, 25)
    print(f"[PASS] Model architecture: {params:,} params, {size_mb:.2f} MB FP32")


def test_losses_backward():
    base = BaseSiamRPN().train()
    z = torch.randn(2, 3, 127, 127)
    x = torch.randn(2, 3, 255, 255)
    loc, cls = base(z, x)
    pred_reg = loc.reshape(2, 4, -1).permute(0, 2, 1).contiguous()
    pred_cls = cls.reshape(2, 2, -1).permute(0, 2, 1).contiguous()
    reg_target = torch.zeros_like(pred_reg)
    labels = torch.zeros((2, 3125), dtype=torch.long)
    labels[:, 1500:1505] = 1
    loss1 = balanced_classification_loss(pred_cls, labels) + 5.0 * regression_loss(pred_reg, reg_target, labels)
    loss1.backward()

    full = QGRSiamRPN()
    full.eval()
    full.quality_head.train()
    anchors = torch.as_tensor(make_anchors(ANTIUAV410_ANCHORS))
    loc, cls, qual = full.forward_quality(z, x)
    pred_reg = loc.reshape(2, 4, -1).permute(0, 2, 1).contiguous()
    q_logits = qual.reshape(2, -1)
    targets = compute_quality_targets(pred_reg.detach(), reg_target, labels, anchors)
    loss2 = sampled_quality_loss(q_logits, targets)
    loss2.backward()
    assert torch.isfinite(loss1) and torch.isfinite(loss2)
    print("[PASS] Stage-1 and Stage-2 loss forward/backward smoke tests")


def test_strict_metrics():
    ious = np.array([0.0, 0.5, 0.75], dtype=np.float64)
    errs = np.array([30.0, 10.0, 5.0], dtype=np.float64)
    metrics = compute_ope_metrics(ious, errs, failure_lengths=[6], presence_correct=2, presence_total=3)
    thresholds = np.linspace(0.0, 1.0, 21)
    expected_auc = float(np.mean([np.mean(ious > t) for t in thresholds]))
    assert abs(metrics["success_auc"] - expected_auc) < 1e-12
    assert abs(metrics["success_curve"][0] - (2.0 / 3.0)) < 1e-12
    assert abs(metrics["precision_20"] - (2.0 / 3.0)) < 1e-12
    assert abs(metrics["slr"] - (6.0 / 3.0)) < 1e-12
    print("[PASS] Strict OPE metrics (IoU > threshold, P20, SLR)")


def test_checkpoints_load_and_hygiene():
    ckpt_dir = REPO_ROOT / "checkpoints"
    expected_ckpts = ["qgr_siamrpn_antiuav410.pth", "qgr_siamrpn_cst_antiuav.pth"]
    for name in expected_ckpts:
        path = ckpt_dir / name
        assert path.is_file(), f"Missing checkpoint: {path}"
        model = QGRSiamRPN()
        meta = load_checkpoint(model, path, device="cpu", strict=True)
        assert meta["architecture"] == "qgr_siamrpn"
        assert len(meta["model_state_dict"]) == 300

    forbidden = [
        re.compile(r"E:\\SOT-data", re.I),
        re.compile(r"G:\\SiamRPN_ir", re.I),
        re.compile(r"C:\\Users\\Admin", re.I),
        re.compile(r"\b(?:r4[-_]?b|r8[-_]?a|r13[-_]?c|r17)\b", re.I),
    ]
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix not in {".py", ".md", ".toml", ".txt"}:
            continue
        if path.name == "test_smoke_and_parity.py":
            continue
        text = path.read_text(encoding="utf-8")
        for pattern in forbidden:
            assert not pattern.search(text), f"Forbidden token {pattern.pattern} found in {path}"
    print("[PASS] Exported checkpoint loading and static hygiene checks")


def _synthetic_ir_sequence(num_frames: int = 35, seed: int = 42):
    rng = np.random.default_rng(seed)
    h, w = 256, 320
    frames = []
    for idx in range(num_frames):
        bg = rng.integers(30, 50, size=(h, w), dtype=np.uint8)
        if idx <= 6:
            cx, cy = 120 + idx * 3, 110 + idx * 2
        elif idx >= 26:
            cx, cy = 240, 180
        else:
            cx = cy = None
        if cx is not None:
            y1, y2 = max(0, cy - 10), min(h, cy + 10)
            x1, x2 = max(0, cx - 12), min(w, cx + 12)
            bg[y1:y2, x1:x2] = 220
        frames.append(bg)
    init_box = np.array([108.0, 100.0, 24.0, 20.0], dtype=np.float32)
    return frames, init_box


def test_parity_with_reference_repo():
    ref_root = Path(r"g:\SiamRPN_ir")
    ckpt_path = REPO_ROOT / "checkpoints" / "qgr_siamrpn_antiuav410.pth"
    orig_ckpt = ref_root / "experiments/r17_50epoch/runs/Anti-UAV410/quality/best.pth"
    if not (ref_root.is_dir() and orig_ckpt.is_file() and ckpt_path.is_file()):
        print("[SKIP] Reference repo not present locally; skipping cross-repo parity test")
        return

    if not hasattr(torch, "inference_mode"):
        setattr(torch, "inference_mode", torch.no_grad)

    if str(ref_root) not in sys.path:
        sys.path.insert(0, str(ref_root))

    c_new = torch.load(str(ckpt_path), map_location="cpu")["model_state_dict"]
    c_old = torch.load(str(orig_ckpt), map_location="cpu")["model_state_dict"]
    assert list(c_new.keys()) == list(c_old.keys())
    assert all(torch.equal(c_new[k], c_old[k]) for k in c_old)

    from experiments.pc_batch_search.batched_normal import enable
    from experiments.r17_50epoch.ablation.quality_only import QualityOnlyRecoveryTracker
    from experiments.r17_50epoch.ablation.symmetric_trackers import VARIANTS as SYM_VARIANTS
    from experiments.r17_50epoch.ablation.trackers import VARIANTS as ABL_VARIANTS
    from experiments.r17_50epoch.efficiency.trackers import QualityOnlyEfficiencyTracker
    from siamrpn.network.quality_model import QualitySiamRPN

    enable()
    frames, init_box = _synthetic_ir_sequence(num_frames=36, seed=7)
    device = torch.device("cpu")

    def run_pair(preset_name: str, ref_model_cls, ref_tracker_cls, **ref_attrs):
        cfg = get_tracker_config(preset_name)
        m_new = (QGRSiamRPN if cfg.use_quality_guidance else NoQualityWrapper)()
        load_checkpoint(m_new, ckpt_path, device=device, strict=True)
        m_new.eval()
        t_new = QGRTracker(m_new, device, config=cfg)

        m_old = ref_model_cls()
        m_old.load_state_dict(c_old)
        m_old.to(device).eval()
        t_old = ref_tracker_cls(m_old, device)
        for k, v in ref_attrs.items():
            setattr(t_old, k, v)

        t_new.initialize(frames[0], init_box.copy())
        t_old.initialize(frames[0], init_box.copy())
        for idx, frame in enumerate(frames[1:], 1):
            b_new, s_new = t_new.track(frame)
            b_old, s_old = t_old.track(frame)
            assert np.allclose(b_new, b_old, atol=1e-4), (
                f"{preset_name} frame {idx} box mismatch: new={b_new} old={b_old}"
            )
            assert abs(s_new - s_old) < 1e-5, (
                f"{preset_name} frame {idx} score mismatch: new={s_new} old={s_old}"
            )
            assert t_new.state == t_old.state, (
                f"{preset_name} frame {idx} state mismatch: new={t_new.state} old={t_old.state}"
            )

    run_pair("full", QualitySiamRPN, QualityOnlyRecoveryTracker)
    run_pair("single_scale", *ABL_VARIANTS["baseline_single_search"][:2])
    run_pair("ms_only", *ABL_VARIANTS["a0_no_recovery"][:2])
    run_pair("ms_lr_gr", *ABL_VARIANTS["a1_raw_only"][:2])
    run_pair("ms_lr", *SYM_VARIANTS["ms_lr"][:2])
    run_pair("ms_gr", *SYM_VARIANTS["ms_gr"][:2])
    run_pair("ms_gr_qg", *SYM_VARIANTS["ms_gr_qg"][:2])
    run_pair("batch_normal_only", QualitySiamRPN, QualityOnlyEfficiencyTracker, serial_recovery=True)
    print("[PASS] 100% trajectory/score/state parity across full model and 7 ablation presets")


if __name__ == "__main__":
    test_model_param_count_and_forward()
    test_losses_backward()
    test_strict_metrics()
    test_checkpoints_load_and_hygiene()
    test_parity_with_reference_repo()
    print("ALL TESTS PASSED")
