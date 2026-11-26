from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Dict, Tuple


@dataclass(frozen=True)
class TrackerConfig:
    search_factors: Tuple[float, ...] = (1.0, 1.5, 2.0)
    penalty_k: float = 0.04
    window_influence: float = 0.32
    update_lr: float = 0.35
    batch_normal: bool = True

    low_score: float = 0.5
    low_frames: int = 3
    trusted_score: float = 0.7
    trusted_frames: int = 3

    use_local_recovery: bool = True
    search_interval: int = 3
    tile_factor: float = 2.0
    tile_step: float = 0.75
    recovery_score: float = 0.7
    confirmations: int = 2
    confirmation_iou: float = 0.3
    weak_quality_score: float = 0.4
    soft_strong_score: float = 0.85

    use_global_recovery: bool = True
    global_start_frames: int = 12
    global_tiles_per_frame: int = 9
    global_factor: float = 1.0
    global_score: float = 0.6
    verification_factor: float = 2.0

    use_quality_guidance: bool = True
    use_takeover_protection: bool = True
    probation_frames: int = 8
    cancel_hold_frames: int = 6
    batch_recovery: bool = True
    recovery_batch_size: int = 3

    def to_dict(self) -> dict:
        data = asdict(self)
        data["search_factors"] = list(self.search_factors)
        return data


_FULL = TrackerConfig()

ABLATION_PRESETS: Dict[str, TrackerConfig] = {
    "full": _FULL,
    "single_scale": replace(
        _FULL,
        search_factors=(1.0,),
        use_local_recovery=False,
        use_global_recovery=False,
        use_quality_guidance=False,
    ),
    "ms_only": replace(
        _FULL,
        search_factors=(1.0, 1.5, 2.0),
        use_local_recovery=False,
        use_global_recovery=False,
        use_quality_guidance=False,
    ),
    "ms_lr": replace(_FULL, use_local_recovery=True, use_global_recovery=False, use_quality_guidance=False),
    "ms_gr": replace(_FULL, use_local_recovery=False, use_global_recovery=True, use_quality_guidance=False),
    "ms_lr_gr": replace(_FULL, use_local_recovery=True, use_global_recovery=True, use_quality_guidance=False),
    "ms_lr_qg": replace(_FULL, use_local_recovery=True, use_global_recovery=False, use_quality_guidance=True),
    "ms_gr_qg": replace(_FULL, use_local_recovery=False, use_global_recovery=True, use_quality_guidance=True),
    "no_takeover_protection": replace(_FULL, use_takeover_protection=False, probation_frames=0, cancel_hold_frames=0),
    "dense_scale": replace(_FULL, search_factors=(0.95, 1.0, 1.05)),
    "dual_scale": replace(_FULL, search_factors=(1.0, 1.5)),
    "single_scale_rec": replace(_FULL, search_factors=(1.0,)),
    "serial_all": replace(_FULL, batch_normal=False, batch_recovery=False),
    "batch_normal_only": replace(_FULL, batch_normal=True, batch_recovery=False),
}


def get_tracker_config(preset: str = "full", **overrides) -> TrackerConfig:
    if preset not in ABLATION_PRESETS:
        raise ValueError(f"Unknown preset {preset!r}. Choose from: {', '.join(ABLATION_PRESETS)}")
    cfg = ABLATION_PRESETS[preset]
    if overrides:
        cfg = replace(cfg, **overrides)
    return cfg
