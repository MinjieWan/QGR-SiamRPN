# QGR-SiamRPN: Siamese Region Proposal Network with Quality-Guided Reacquisition for Infrared UAV Tracking

Official PyTorch implementation of **QGR-SiamRPN** (*Siamese Region Proposal Network with Quality-Guided Reacquisition for Infrared UAV Tracking*).

## Overview

![QGR-SiamRPN Architecture](assets/architecture.png)

Distant infrared UAV targets occupy very few pixels, lack distinct texture features, and suffer from low signal-to-clutter ratios (SCR), making trackers prone to drift and persistent target loss under cloud occlusion or complex thermal clutter. **QGR-SiamRPN** (`4.32 M` / `4,316,771` parameters, `17.35 MB` FP32 weights and buffers) addresses these challenges through coordinated local and global search without introducing a separate detector:

- **Lightweight Three-Branch Architecture**: Truncated stride-8 `MobileNetV2` backbone (`96` channels), `1×1 Conv+BN` projection neck (`256` channels, `7×7` central template crop), and three independent depth-wise cross-correlation (DW-XCorr) heads (`CLS Head`, `REG Head`, and `Quality Head`) over `25×25×5 = 3,125` anchors.
- **Parallel Three-Scale Search**: Evaluates scales `{1.0, 1.5, 2.0}` in parallel (`Batch=3`) with consistent shape/scale deformation penalties computed in original-image pixel coordinates, while monitoring raw foreground confidence in real time.
- **Decoupled Quality-Guided Decision**: Stage-2 training optimizes the `Quality Head` to estimate candidate-box IoU; during recovery, `p_cls * sigmoid(q)` ranks all decoded anchors while trajectory takeover is governed independently by raw classification probability thresholds and temporal IoU consistency.
- **Time-Shared Local & Delayed Global Reacquisition**: Normal multi-scale search continues on every frame while periodic `3×3` local neighborhood search (`T_L = 3`) and delayed rotating global grid scanning (`n > 12`, `Batch=3`) execute in intervening frames, stabilized by single-frame `2.0x` global verification and post-takeover probation/cancellation hold.

---

## Main Results (Strict OPE Protocol)

All metrics follow the strict one-pass evaluation (OPE) protocol in the paper:
- **AUC**: Area under the success curve evaluated with strict inequality `IoU > τ` across 21 thresholds `τ ∈ {0.00, 0.05, ..., 1.00}`.
- **P20**: Percentage of visible frames with center location error `<= 20` px.
- **SLR**: Sustained Loss Rate — fraction of visible frames belonging to continuous failure intervals of length `>= 5` with `IoU < 0.1` (target absence breaks an interval).

### In-Domain Test Performance

| Dataset | Split | AUC (%) | P20 (%) | SLR (%) | FPS |
|---|---|---:|---:|---:|---:|
| Anti-UAV410 | Test (120 seqs) | 61.23 | 82.23 | 17.60 | 100.53 |
| CST-AntiUAV | Test (60 seqs) | 42.31 | 58.20 | 42.49 | 69.07 |

### Validation Performance

| Dataset | Split | AUC (%) | P20 (%) | SLR (%) | FPS |
|---|---|---:|---:|---:|---:|
| Anti-UAV410 | Val (90 seqs) | 64.69 | 85.66 | 14.51 | 105.02 |
| CST-AntiUAV | Val (40 seqs) | 44.61 | 61.29 | 39.05 | 85.73 |

### Cross-Dataset Generalization

| Train Source → Test Target | AUC (%) | P20 (%) | SLR (%) | FPS |
|---|---:|---:|---:|---:|
| Anti-UAV410 → CST-AntiUAV (Test) | 31.75 | 50.88 | 49.59 | 80.57 |
| CST-AntiUAV → Anti-UAV410 (Test) | 48.52 | 73.27 | 26.68 | 80.54 |

---

## Pretrained Checkpoints

| Checkpoint | Training Dataset | Best Val Epoch (Stage-2) | SHA256 |
|---|---|---:|---|
| [`checkpoints/qgr_siamrpn_antiuav410.pth`](checkpoints/qgr_siamrpn_antiuav410.pth) | Anti-UAV410 (`train`) | 10 / 10 | `8b2a6a21f39ab79dd825451b50f96a336ecc67c9b06f2b2ff68697273f722c8c` |
| [`checkpoints/qgr_siamrpn_cst_antiuav.pth`](checkpoints/qgr_siamrpn_cst_antiuav.pth) | CST-AntiUAV (`train`) | 2 / 10 | `5c2cd62af440830b6616bb4fd3585130034cc4fcab89fe6a37408d5f795cff43` |

---

## Installation

```bash
git clone https://github.com/MinjieWan/QGR-SiamRPN.git
cd QGR-SiamRPN

conda create -n qgr-siamrpn python=3.9 -y
conda activate qgr-siamrpn
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

Tested with Python `3.9`, PyTorch `1.7.1 / 1.12.0+`, torchvision `0.8.2+`, and OpenCV `4.5+`.

---

## Dataset Preparation

Arrange **Anti-UAV410** and/or **CST-AntiUAV** splits as follows:

```text
<DATA_ROOT>/
├── train/
│   ├── <seq_001>/
│   │   ├── 000001.jpg          # or img/000001.jpg
│   │   └── IR_label.json       # "gt_rect" (Anti-UAV410) or "gt" (CST-AntiUAV) and "exist"
│   └── ...
├── val/
└── test/
```

Dataset label format (`gt_rect` vs. `gt`) is detected automatically by `--dataset auto`.

---

## Evaluation & Ablations

### In-Domain Test Evaluation

```bash
# Anti-UAV410 Test
python scripts/evaluate.py \
  --data-root /path/to/Anti-UAV410 \
  --split test \
  --checkpoint checkpoints/qgr_siamrpn_antiuav410.pth \
  --preset full

# CST-AntiUAV Test
python scripts/evaluate.py \
  --data-root /path/to/CST-AntiUAV \
  --split test \
  --checkpoint checkpoints/qgr_siamrpn_cst_antiuav.pth \
  --preset full
```

### Cross-Dataset Evaluation

```bash
# Anti-UAV410 -> CST-AntiUAV
python scripts/evaluate.py \
  --data-root /path/to/CST-AntiUAV \
  --split test \
  --checkpoint checkpoints/qgr_siamrpn_antiuav410.pth \
  --preset full

# CST-AntiUAV -> Anti-UAV410
python scripts/evaluate.py \
  --data-root /path/to/Anti-UAV410 \
  --split test \
  --checkpoint checkpoints/qgr_siamrpn_cst_antiuav.pth \
  --preset full
```

### Reproducing Paper Ablations (`--preset`)

- **Core module combinations**: `single_scale`, `ms_only`, `ms_lr`, `ms_gr`, `ms_lr_gr`, `ms_lr_qg`, `ms_gr_qg`, `full`
- **Takeover stability**: `no_takeover_protection`
- **Normal search scale sets**: `dense_scale` (`0.95, 1.0, 1.05`), `dual_scale` (`1.0, 1.5`), `single_scale_rec` (`1.0`)
- **Inference execution modes**: `serial_all`, `batch_normal_only`, `full`

---

## Training

### Stage 1: Base Network (`CLS Head` + `REG Head`, 50 Epochs)

```bash
python scripts/train_base.py \
  --data-root /path/to/Anti-UAV410 \
  --output runs/antiuav410/base \
  --epochs 50
```

### Stage 2: Quality Head (`Quality Head` Only, 10 Epochs)

```bash
python scripts/train_quality.py \
  --data-root /path/to/Anti-UAV410 \
  --base runs/antiuav410/base/best.pth \
  --output runs/antiuav410/quality \
  --epochs 10
```

---

## Single-Sequence Demo

```bash
python scripts/demo.py \
  --sequence-dir /path/to/Anti-UAV410/test/<sequence_name> \
  --checkpoint checkpoints/qgr_siamrpn_antiuav410.pth \
  --output-video demo_output.mp4
```

---

## Verification

```bash
python tests/test_smoke_and_parity.py
```

---

## Repository Structure

```text
QGR-SiamRPN/
├── assets/
│   └── architecture.png
├── checkpoints/
│   ├── qgr_siamrpn_antiuav410.pth
│   └── qgr_siamrpn_cst_antiuav.pth
├── qgr_siamrpn/
│   ├── data/
│   │   ├── pairs.py
│   │   └── sequences.py
│   ├── models/
│   │   ├── backbone.py
│   │   └── qgr_siamrpn.py
│   ├── tracking/
│   │   ├── base_tracker.py
│   │   ├── config.py
│   │   └── qgr_tracker.py
│   └── utils/
│       ├── anchors.py
│       ├── checkpoint.py
│       ├── losses.py
│       └── metrics.py
├── scripts/
│   ├── demo.py
│   ├── evaluate.py
│   ├── train_base.py
│   └── train_quality.py
├── tests/
│   └── test_smoke_and_parity.py
├── LICENSE
├── pyproject.toml
├── README.md
└── requirements.txt
```

---

## Citation

If you find this work helpful in your research, please cite:

```bibtex
@article{wan2026qgrsiamrpn,
  title   = {Siamese Region Proposal Network with Quality-Guided Reacquisition for Infrared UAV Tracking},
  author  = {Wan, Minjie and Gao, Guanghui and Qian, Weixian and Kong, Xiaofang and Gu, Guohua and Chen, Qian},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026}
}
```
