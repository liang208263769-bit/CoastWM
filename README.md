<div align="center">

# CoastWM: Cross-Modal Outage-Aware Spatiotemporal World Model for Visible-Thermal Tracking

<p>
  <a href="https://liang208263769-bit.github.io/CoastWM"><img src="https://img.shields.io/badge/Website-CoastWM-2563EB?style=flat-square" alt="Website"></a>
  <a href="https://github.com/liang208263769-bit/CoastWM"><img src="https://img.shields.io/badge/Code-GitHub-181717?style=flat-square&logo=github" alt="GitHub"></a>
  <a href="https://huggingface.co/liang208263769-bit/CoastWM"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model%20Weights-CoastWM-FFD21E?style=flat-square" alt="HuggingFace"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-16A34A?style=flat-square" alt="License"></a>
  <img src="https://img.shields.io/badge/PyTorch-1.13%2B%20%7C%202.x-EE4C2C?style=flat-square" alt="PyTorch">
</p>

**Author:** Hongrui Liang  
**Contact:** Hongrui Liang (liang208263769@gmail.com)  
**Paper:** [arXiv:2612.39117](https://arxiv.org/abs/2612.39117)  
**Code:** [github.com/liang208263769-bit/CoastWM](https://github.com/liang208263769-bit/CoastWM)  
**Model Weights:** [huggingface.co/liang208263769-bit/CoastWM](https://huggingface.co/liang208263769-bit/CoastWM)  
**Website:** [CoastWM](https://liang208263769-bit.github.io/CoastWM)

<sub>College of Control Science and Engineering, Zhejiang University</sub>

<br>

<img src="assets/demo_worldmodel_rollout.gif" width="98%" alt="CoastWM 10-step causal world model rollout">
<p><em>On-demand 10-step causal rollout under full sensor blackout: Optical Flow (Stage 1) -> Relative 3D Depth (Stage 2) -> Readout Attention (Stage 3/4) -> Decoded Box Trajectory.</em></p>

</div>

---

## Overview

**CoastWM** is a lightweight (17.69M-parameter) appearance-dynamics framework for flag-free RGB-T UAV tracking under modality outages. It couples a frozen 9.56M cross-modal observer (**LightFC-X**) with an 8.13M learnable three-stage directed latent world model (**CoastWMModel**) and an **Anti-Deadlock State-Machine Gate (AD-Gate)**:

1. **Stage-Causal Latent Rollout ($C \rightarrow F \rightarrow P \rightarrow \hat{Z}$):** From a variable short history ($K \in \{1,\dots,8\}$), the world model sequentially predicts optical flow ($F$), relative 3D point maps ($P$) via forward feature splatting, and future latent features ($\hat{Z}$) over a $H=10$ horizon.
2. **Differential Template Readout:** Decodes multi-step motion priors across the 10-step neural horizon and applies damped velocity extrapolation beyond $H=10$.
3. **Flag-Free On-Demand Arbitration (AD-Gate):** Coordinates normal tracking, on-demand FP16 world-model coasting, glare-aware adaptation, soft-relocking, and anti-deadlock escape using pixel statistics without external outage flags.

<div align="center">
  <img src="assets/architecture.png" width="98%" alt="CoastWM Architecture">
  <p><em>Overall CoastWM architecture coupling the frozen observer (9.56M), directed latent world model (8.13M), differential template readout, and AD-Gate arbitration.</em></p>
</div>

---

## Internal Rollout & AD-Gate Dynamics

<div align="center">
  <img src="assets/internals_rollout.png" width="98%" alt="World Model Internal Rollout Mechanism">
  <p><em>Stage-by-stage latent rollout visualization during dual-modality blackout (Input = 0): predicted optical flow, relative 3D depth, template readout attention shift, and closed-loop tracking output.</em></p>
</div>

<div align="center">
  <img src="assets/adgate_timeline.png" width="76%" alt="AD-Gate State-Machine Timeline">
  <p><em>AD-Gate state transitions across Track (U), on-demand Coast (H), Soft-Relock, and anti-deadlock Escape.</em></p>
</div>

---

## Video Examples

All demos below are directly aligned with the qualitative figures in our paper (**Fig. 5**, **Fig. 6**, and **Fig. 7**), plus a zero-shot six-tracker aerial comparison on VTUAV. Unified visualization colors: **Yellow** = committed tracker output (`committed_box_rgb_xywh`), **Blue** = ground truth (when available), **Dashed** = competing baselines.

### 1. LasHeR Outage Protocols (Paper Fig. 6)

**Dual-Modality Outage (`truckgonorth`, Occ-20, `t=40..59`):**  
Under a 20-frame full RGB+TIR blackout (same sequence as the Fig. 5 rollout teaser above), CoastWM coasts smoothly along the vehicle trajectory and relocks upon recovery, whereas LightFC-X drifts off target.

<div align="center">
  <img src="assets/demo_lasher_occ20_truck.gif" width="92%" alt="LasHeR truckgonorth Occ-20 dual outage comparison">
</div>

<br>

**Periodic Sensor Blanking (`silvercarturn`, NUC-Blank, 8-frame blanking every 60 frames):**  
Across recurring periodic blanking windows on a turning vehicle, CoastWM keeps tight alignment with ground truth while LightFC-X loses the target during the blackout intervals.

<div align="center">
  <img src="assets/demo_lasher_nuc_silvercarturn.gif" width="92%" alt="LasHeR silvercarturn NUC-Blank comparison">
</div>

<br>

**Visible-Channel Dropout (`bikeinrain`, RGB-Drop-20, `t=40..59`):**  
When the RGB stream drops to zero in rainy low-contrast scenes while thermal stays live, CoastWM preserves tight localization whereas LightFC-X suffers severe scale expansion.

<div align="center">
  <img src="assets/demo_lasher_rgbdrop_bikeinrain.gif" width="92%" alt="LasHeR bikeinrain RGB-Drop-20 comparison">
</div>

<br>

<div align="center">
  <img src="assets/qualitative_benchmarks.png" width="98%" alt="Paper Fig. 6 qualitative comparison across LasHeR outage protocols">
  <p><em>Paper Fig. 6 summary panel across Occ-20 (truckgonorth), NUC-Blank (silvercarturn), and RGB-Drop-20 (bikeinrain).</em></p>
</div>

### 2. Zero-Shot Aerial Benchmark (`VTUAV`, 1080p, Six-Tracker SOTA Comparison)

**Aerial High-Speed Vehicle (`car_094`, Six-Tracker Comparison):**  
CoastWM (17.69M, IoU = 0.842) coasts smoothly across full blackout and relocks immediately, while SUTrack (213.3M), BAT (92.8M), ViPT (93.4M), SDSTrack (107.8M), and LightFC-X drift away.

<div align="center">
  <img src="assets/demo_vtuav_6way_car.gif" width="98%" alt="Six-way SOTA comparison on VTUAV car_094">
</div>

<br>

**Aerial Cluttered Roadside E-Bike (`elebike_023`, Six-Tracker Comparison):**  
CoastWM (17.69M, IoU = 0.855) tracks continuously through the 20-frame blackout and maintains tight lock upon recovery, whereas SUTrack (213.3M, IoU = 0.383), ViPT (93.4M, IoU = 0.256), SDSTrack (107.8M, IoU = 0.252), and LightFC-X (IoU = 0.282) drift onto parked vehicles or background, and BAT (92.8M, IoU = 0.670) lags behind.

<div align="center">
  <img src="assets/demo_vtuav_6way_elebike.gif" width="98%" alt="Six-way SOTA comparison on VTUAV elebike_023">
</div>

### 3. Real-World 1080p UAV Field Flights (Paper Fig. 7)

**Tree-Canopy Occlusion (`clip01_canopy_occ`, Paper Fig. 7a):**  
Onboard DJI UAV footage tracking an electric scooter passing beneath dense tree canopy; CoastWM stays locked through repeated foliage occlusions compared against KF + AD-Gate, Freeze + Expand, and LightFC-X.

<div align="center">
  <img src="assets/demo_uav_canopy_occ.gif" width="92%" alt="Real-world UAV canopy occlusion clip01">
</div>

<br>

**76-Frame Solid Overpass Occlusion (`clip02_overpass_turn`, Paper Fig. 7b):**  
During a 2.5-second (76-frame) solid overpass occlusion captured onboard a DJI UAV, CoastWM triggers sparse on-demand world-model rollouts (yellow markers on the AD-Gate confidence timeline) and relocks cleanly upon re-emergence.

<div align="center">
  <img src="assets/demo_uav_field_overpass.gif" width="94%" alt="Real-world DJI UAV 76-frame overpass occlusion clip02">
</div>

<br>

**Dusk Rapid Gimbal Pan (`clip07_dusk_car_pan`, Paper Fig. 7c):**  
Fast dusk vehicle tracking with abrupt UAV gimbal panning; CoastWM remains centered on the moving car while baseline trackers lag or drift.

<div align="center">
  <img src="assets/demo_uav_dusk_car_pan.gif" width="92%" alt="Real-world UAV dusk car rapid pan clip07">
</div>

<br>

<div align="center">
  <img src="assets/uav_field_validation.png" width="98%" alt="Paper Fig. 7 real-world 1080p UAV field validation">
  <p><em>Paper Fig. 7 summary panel across real-world 1080p UAV field flights (clip01_canopy_occ, clip02_overpass_turn, and clip07_dusk_car_pan).</em></p>
</div>

---

## Repository Structure

```text
CoastWM/
├── coastwm/                     # Core package (CoastWMModel, AD-Gate, observer adapter, tracker, training)
│   ├── models/                  # SegmentModel, TargetWM, CoastWMModel (C -> F -> P -> Z)
│   ├── training/                # Four-stage curriculum losses and short-history sampling
│   └── datasets/                # LasHeR and VTUAV loaders with OPE / MPR metrics
├── packages/
│   └── lightfcx/                # Embedded LightFC-X inference code (MIT License)
├── configs/                     # Frozen model_config.json, normalization.json, and gate_config.json
├── assets/                      # Architecture figures and demo animations
├── docs/                        # Project website (GitHub Pages)
├── scripts/                     # Checkpoint conversion and checksum helper
├── inference.py                 # Single-sequence RGB-T inference and visualization
├── eval_benchmark.py            # LasHeR and VTUAV benchmark evaluation
├── train.py                     # Four-stage curriculum training script
├── pyproject.toml               # Package dependencies and build config
├── NOTICE                       # Third-party license attributions
└── LICENSE                      # MIT License
```

---

## Installation

Requires Python 3.9+ (3.10/3.11 recommended) and a CUDA-enabled GPU.

```bash
git clone https://github.com/liang208263769-bit/CoastWM.git
cd CoastWM

# Using uv (recommended)
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e packages/lightfcx -e .

# Or using pip
pip install -e packages/lightfcx -e .
```

Tested with `torch 1.13.1+cu117` and `torch 2.7.1+cu126`.

---

## Required Model Assets

`CoastWM.safetensors` contains only the 8.13M world-model parameters and requires two weight files for inference:

1. **CoastWM World Model (`CoastWM.safetensors`, 31.0 MB):**  
   Download from Hugging Face: [`liang208263769-bit/CoastWM`](https://huggingface.co/liang208263769-bit/CoastWM)  
   Original `.pt` checkpoints are also supported directly.
2. **Frozen LightFC-X Observer (`RGBTer_lightfc_ep0045.pth.tar`, 9.56M):**  
   Download from the official [LightFC-X](https://github.com/LiYunfengLYF/LightFC-X) repository (SHA-256: `27799f26b166568bc412d285b2c718a0ca72323846b3f5b22d5b98602991c9eb`).

Frozen configuration files (`configs/model_config.json`, `configs/normalization.json`, and `configs/gate_config.json`) are included in this repository and mirrored on Hugging Face.

---

## Quickstart Inference

Run tracking on paired RGB and thermal frames:

```bash
python inference.py \
  --rgb-dir /path/to/seq/visible \
  --ir-dir /path/to/seq/infrared \
  --init-box "120,240,80,90" \
  --checkpoint /path/to/CoastWM.safetensors \
  --base-ckpt /path/to/RGBTer_lightfc_ep0045.pth.tar \
  --out-dir outputs/demo \
  --save-video \
  --save-raw
```

- Pass `--seq-dir /path/to/seq` for standard LasHeR folders containing `visible/`, `infrared/`, and `visible.txt` / `init.txt`.
- Add `--degradation both --deg-start 40 --deg-duration 20` (or `rgb_only`, `nuc_blank`, `nuc_hold`) to simulate flag-free outages.

### Output Files
- `<seq>_<variant>.txt`: Per-frame committed tracking boxes (`x,y,w,h`).
- `<seq>_<variant>_summary.json`: Sequence runtime, FPS, coasting ratio, and world-model wake-up statistics.
- `<seq>_<variant>_vis.mp4` (with `--save-video`): Side-by-side RGB/TIR visualization video.
- `internals/<seq>_tXXX_internals.npz` (with `--save-raw`): Predicted optical flow, 3D point maps, future latent features, and readout logits captured on outage wake-up.

---

## Benchmark Evaluation & Training

### LasHeR (245 Test Sequences)
```bash
python eval_benchmark.py \
  --dataset lasher \
  --dataset-root /path/to/LasHeR/testingset \
  --checkpoint /path/to/CoastWM.safetensors \
  --base-ckpt /path/to/RGBTer_lightfc_ep0045.pth.tar \
  --protocols occ20 rgb_drop20 nuc_blank nuc_hold clean_full \
  --variants coastwm lightfcx freeze_expand cv_gated kalman_gated \
  --out-dir outputs/eval_lasher245
```

### VTUAV Zero-Shot Aerial Evaluation (Sparse Stride=10)
```bash
python eval_benchmark.py \
  --dataset vtuav \
  --dataset-root /path/to/VTUAV/sequences \
  --checkpoint /path/to/CoastWM.safetensors \
  --base-ckpt /path/to/RGBTer_lightfc_ep0045.pth.tar \
  --protocols clean_150 occ10 occ20 rgb_drop20 nuc_blank nuc_hold \
  --variants coastwm lightfcx freeze_expand cv_gated kalman_gated \
  --out-dir outputs/eval_vtuav
```

### Training (4-Stage Curriculum)
```bash
python train.py \
  --train-npz /path/to/prepared_train_windows.npz \
  --base-ckpt /path/to/RGBTer_lightfc_ep0045.pth.tar \
  --model-config configs/model_config.json \
  --normalization configs/normalization.json \
  --variant chain \
  --out-dir outputs/train_coastwm
```

---

## Main Quantitative Results

### 1. LasHeR (Full 245 Test Sequences)

| Tracker | Params (M) | Clean-Full (PR / SR) | Occ-20 (PR / SR / $\mathrm{IoU}_{\mathrm{out}}$) | NUC-Blank (PR / SR) |
| :--- | :---: | :---: | :---: | :---: |
| ViPT | 92.83 | 65.1 / 52.5 | 44.32 / 36.22 / 0.0243 | 44.35 / 37.85 |
| BAT | 92.83 | 70.2 / 56.3 | 48.03 / 38.94 / 0.0252 | 47.53 / 40.16 |
| SDSTrack | 109.10 | 66.5 / 53.1 | 44.22 / 36.02 / 0.0235 | 45.49 / 38.33 |
| SUTrack-B224 | 213.30 | **74.0 / 60.0** | 62.66 / 52.10 / 0.0231 | 59.50 / 49.42 |
| LightFC-X (Base) | 9.56 | 63.1 / 49.9 | 43.00 / 35.23 / 0.0489 | 45.95 / 37.52 |
| **CoastWM (Ours)** | **17.69** | 63.0 / 49.8 | **66.58 / 53.26 / 0.3323** | **69.62 / 55.32** |

*CoastWM triggers world-model rollouts on 3.0% to 3.6% of frames across LasHeR protocols at 17.5 to 18.1 FPS on a single GPU.*

### 2. Zero-Shot Aerial Transfer on VTUAV (30 Stratified Sequences, MPR %)

| Method | Clean-150 | Occ-10 | Occ-20 | RGB-Drop-20 | NUC-Blank | NUC-Hold | **Avg.** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LightFC-X | 93.78 | 45.78 | 37.56 | 68.67 | 48.89 | 82.22 | 62.82 |
| CV-Gate | 94.00 | 91.55 | 90.00 | 70.89 | 90.00 | 82.67 | 86.52 |
| KF-Gate | 90.44 | 89.11 | 83.33 | 87.11 | 84.67 | 87.56 | 87.04 |
| Freeze-Exp | 92.67 | 92.89 | **91.11** | **89.78** | 89.33 | 89.11 | 90.81 |
| **CoastWM (Ours)** | **95.33** | **93.56** | **91.11** | 82.89 | **94.67** | **90.67** | **91.37** |

---

## Citation

```bibtex
@article{liang2026coastwm,
  title   = {CoastWM: Cross-Modal Outage-Aware Spatiotemporal World Model for Visible-Thermal Tracking},
  author  = {Liang, Hongrui},
  journal = {arXiv preprint arXiv:2612.39117},
  year    = {2026}
}
```

---

## License & Acknowledgements

Released under the [MIT License](LICENSE). Embedded observer components in `packages/lightfcx/` are adapted from [LightFC-X](https://github.com/LiYunfengLYF/LightFC-X) under the MIT License; see [NOTICE](NOTICE) for third-party attributions.
