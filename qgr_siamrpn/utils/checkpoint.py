from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import torch

VALID_BASE_ARCHS = {"qgr_siamrpn_base", "r1_mobilenetv2_single_rpn", "r1_mobilenetv2_siamrpn"}
VALID_FULL_ARCHS = {"qgr_siamrpn", "r8a_r4b_frozen_plus_quality_head"}


def _expected_archs(model: torch.nn.Module) -> set[str]:
    arch = getattr(model, "architecture", "")
    if arch == "qgr_siamrpn_base":
        return VALID_BASE_ARCHS
    if arch == "qgr_siamrpn":
        return VALID_FULL_ARCHS | VALID_BASE_ARCHS
    return {arch}


def load_checkpoint(
    model: torch.nn.Module,
    path: str | Path,
    device: str | torch.device = "cpu",
    strict: bool = True,
) -> Dict[str, Any]:
    ckpt = torch.load(str(path), map_location="cpu")
    ckpt_arch = ckpt.get("architecture") if isinstance(ckpt, dict) else None
    if ckpt_arch is not None and ckpt_arch not in _expected_archs(model):
        raise ValueError(
            f"Checkpoint architecture mismatch: {ckpt_arch!r} is incompatible with {model.architecture!r}"
        )
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    if getattr(model, "architecture", "") == "qgr_siamrpn" and strict:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected state_dict keys: {unexpected}")
        if missing:
            non_quality = [k for k in missing if not k.startswith("quality_head.")]
            if non_quality or ckpt_arch not in VALID_BASE_ARCHS:
                raise RuntimeError(f"Missing state_dict keys: {missing}")
    else:
        model.load_state_dict(state_dict, strict=strict)
    model.to(device)
    return ckpt if isinstance(ckpt, dict) else {"model_state_dict": state_dict}


def count_parameters(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def fp32_storage_mb(model: torch.nn.Module) -> float:
    param_bytes = sum(p.numel() * 4 for p in model.parameters())
    buffer_bytes = sum(b.numel() * 4 for b in model.buffers())
    return float((param_bytes + buffer_bytes) / 1e6)
