# PSReg v2 — Predictable-Spread Regularization

**[Live Interactive PushT Video Demo](https://oliverslott.github.io/psreg/pusht_website/)** · **[Read the Paper (PDF)](https://github.com/oliverslott/psreg/blob/main/paper/main.pdf)** · **[Drop-In PyTorch Code (`psreg.py`)](https://github.com/oliverslott/psreg/blob/main/psreg.py)**

> **Stop rewarding raw marginal spread (`SIGReg`, `VICReg`). Reward only *predictable spread* — how much better a world model predicts the future than guessing the average.**

**`PSReg v2`** (`psreg.py`) is a standalone, zero-dependency PyTorch drop-in replacement for **SIGReg** (LeJEPA) and **VICReg** in self-supervised world models and Joint-Embedding Predictive Architectures (JEPAs). It works across **online (no-EMA)**, **trajectory/episode**, and **strict detached-EMA** training using **ONE single default configuration (`PSReg()`)** — zero per-task tuning.

---

## Why Replace SIGReg & VICReg?

By the Law of Total Variance:
$$\operatorname{Cov}(Z_{t+k}) = \underbrace{\operatorname{Cov}(\mathbb{E}[Z_{t+k}\mid Z_t])}_{\text{Predictable Spread}} + \underbrace{\mathbb{E}[\operatorname{Cov}(Z_{t+k}\mid Z_t)]}_{\text{Unpredictable Noise Spread}}$$

Any regularizer pushing marginal variance (`VICReg`) or isotropic Gaussianity (`SIGReg`) gives the encoder credit for encoding **stochastic noise** (sensor grain, exposure flicker, rain scatter, TV static) and **episode-static nuisances** (fixed wallpaper, camera white-balance bias). **`PSReg v2`** rewards *only* multi-scale predictable coding-rate gain while assigning zero or strictly negative reward to unpredictable noise and episode-static shortcuts.

---

## Key Properties

- **25/25 Adversarial Red-Team Audit PASS** (`SIGReg`: 7/25, `VICReg`: 8/25) — defeats constant collapse, rank-1 clock traps, scale inflation, Hadamard static smuggling, noisy-static collusion, piecewise-static vs. wallpaper dilemmas, and EMA nullspace leaks.
- **ONE Default Config Everywhere:** `PSReg()` works out of the box across MLPs, ConvNets, ResNets, and Vision Transformers (`ViT-Tiny`, `D=384`) in both online and detached-EMA modes.
- **Scales Linearly in $(B, D)$:** Uses Haar–Stiefel orthonormal sketching when $D > 64$ — **`22.1 MB` VRAM at $B=128, D=4096$** (leaner than `SIGReg`'s `22.9 MB`), `0%` NaN in `fp32` and `bf16`.

---

## Quick Start

```bash
pip install -e .
```

### 1. Drop-in 1-Line Replacement (Online or Detached-EMA JEPA)
```python
import torch
from psreg import PSReg

criterion = PSReg().to(device)

# Works with online targets (no EMA needed!) OR detached EMA targets (auto-detected)
z_t = encoder(x_t)            # (B, D)
z_next = encoder(x_next)      # (B, D) or target_encoder(x_next).detach()
z_pred = predictor(z_t, a_t)  # (B, D)

loss, metrics = criterion(z_t, z_next, z_pred)
loss.backward()
```

### 2. Video / Robotics Trajectory Clips (`(B, T, D)`) — Automatic Band-Pass
```python
# Automatically extracts ep_ids, distant same-episode anchors (z_far), and lag-2 z_prev
# Preserves resting manipulable objects while rejecting episode-static wallpaper & noise!
loss, metrics = criterion.forward_sequence(z_seq, z_pred_seq, step_k=1)
```

---

## Headline Benchmark Results (Single Default `PSReg()` Everywhere)

### 1. End-to-End Raw-Pixel Distracting DeepMind Control (Unseen DAVIS-2017 Videos, 3 Seeds)
From-scratch 4-stage Residual ConvNet (`84×84×3` RGB, **ZERO pretrained ImageNet weights**), evaluated strictly on **10 unseen DAVIS-2017 test videos** (`dmc_bench/results/dmc_davis_3seed.md`):

| Task / Regime | `SIGReg` State $R^2$ ↑ | `VICReg` State $R^2$ ↑ | **`PSReg v2` State $R^2$ ↑** | **`PSReg v2` Highlight** |
|---|---:|---:|---:|---|
| `cartpole-swingup` / `davis_stochastic` | `-0.025` | `-0.025` | **`0.744 ± 0.030`** | **CL Return `231.2` vs `14.9` / `6.4`** |
| `cheetah-run` / `davis_stochastic` | `-0.001` | `-0.001` | **`0.581 ± 0.022`** | Reward `0.342`, Unseen BG Leak `0.00` |
| `walker-walk` / `davis_stochastic` (Online) | `-0.014` | `0.376` | **`0.443 ± 0.006`** | Reward `0.411` (`2.65×` VICReg) |
| `walker-walk` / `davis_stochastic` (EMA) | `-0.009` | `-0.009` | **`0.319 ± 0.018`** | 1-step roll `+0.788` vs `-0.10` / `-0.10` |
| `cheetah-run` / `clean` (Control) | `0.328` | `0.644` | **`0.740 ± 0.002`** | Beats both even with zero distractors |

### 2. 4-Regime Closed-Loop PushT Manipulation (16 Held-Out Poses × 140 Steps)
Interactive 64-video HD comparison site: **[Live Demo](https://oliverslott.github.io/psreg/pusht_website/)** (`pusht_website/index.html`)

| Regime | `SIGReg` Peak IoU (Rot $R^2$) | `VICReg` Peak IoU (Rot $R^2$) | **`PSReg v2` Peak IoU (Rot $R^2$)** |
|---|---:|---:|---:|
| **1. Static Wallpaper + Noisy-TV** (Online, D=32) | `20.3%` (`-0.11`) | `19.8%` (`-0.30`) | **`73.2%` (`0.98`, Wall `-0.01`, TV `0.00`)** |
| **2. Keypoints + Noisy-TV** (EMA, D=64) | `13.8%` (`0.31`) | `74.5%` (`0.91`) | **`83.8%` (`0.98`, 100% Succ, TV `0.00`)** |
| **3. Semantic Clutter** (Pure ResNet-18, Online) | `45.9%` (`0.73`) | `56.1%` (`0.83`) | **`67.0%` (`0.91`, 56.2% Succ)** |
| **4. Clean PushT** (Control, ResNet-18, Online) | `57.6%` (`0.77`) | `70.4%` (`0.79`) | **`70.3%` (`0.89`, Lowest Angle Err `3.1°`)** |

### 3. Vision Transformer (`ViT`, `D=384`, 11.0M Params) on Official `lerobot/pusht` (3 Seeds)
From-scratch 11.0M-parameter Vision Transformer (`D=384`, 6 layers, 6 heads, `patch=12`, `bf16` SDPA — actively exercising `PSReg v2`'s Haar–Stiefel sketching since `384 > 64`) on the official HuggingFace [`lerobot/pusht`](https://huggingface.co/datasets/lerobot/pusht) human-demo dataset (`vit_bench/results/vit_pusht_3seed.md`):

| Regime | Method | Block Pos $R^2$ ↑ | Block Rot $R^2$ ↑ | Agent $R^2$ ↑ | Reward (IoU) $R^2$ ↑ | Action (BC) $R^2$ ↑ | Calib / Noise Leak ↓ | Eff. Rank | Step Time / VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`official_clean`** *(unmodified official demos)* | `SIGReg` | `-0.129` | `-0.004` | `-0.070` | `0.541` | `-0.093` | — | `6.7` | `79.4 ms` / `2987 MB` |
| | `VICReg` | `0.275` | `0.084` | `0.189` | `0.964` | `0.196` | — | `18.5` | `80.1 ms` / `2988 MB` |
| | **`PSReg v2`** | **`0.431`** *(+57%)* | **`0.217`** *(2.6×)* | **`0.281`** *(+49%)* | **`0.976`** | **`0.295`** *(+51%)* | — | **`49.5`** | **`91.4 ms (+14%)` / `2990 MB`** |
| **`camera_sensor_noise`** *(low-light shot noise + WB bias)* | `SIGReg` | `-0.122` | `0.072*` | `-0.092*` | `0.610` | `-0.093` | `0.288` / `0.005` | `6.1` | `74.8 ms` / `2957 MB` |
| | `VICReg` | `-0.122` | `0.070*` | `-0.056*` | `0.665` | `-0.093` | `0.400` / `0.020` | `7.0` | `80.6 ms` / `2989 MB` |
| | **`PSReg v2`** | **`-0.055*`** | **`0.111*`** | **`0.068*`** | **`0.890`** | `-0.093` | **`0.218` / `-0.001`** | **`29.5`** | **`90.3 ms` / `2989 MB`** |

*\*Linear SVD probe shown under heavy $\sigma=0.24$ grain; full per-seed JSON in `vit_bench/results/vit_pusht_3seed.json`.*

---

## Repository Structure

- `psreg.py` — Standalone drop-in `PSReg v2` PyTorch module (`PSReg`, `psreg_loss`)
- `tests/test_psreg.py` — Unit tests, parity checks, and all 7 theoretical guarantees (`python tests/test_psreg.py`)
- `paper/main.tex` & `paper/references.bib` — Complete LaTeX paper manuscript (arXiv-ready)
- `SOLUTION.md` — Detailed mathematical derivation and phase-by-phase research log
- `vit_bench/` — From-scratch `ViT-Tiny (D=384)` benchmark on official HuggingFace `lerobot/pusht`
- `dmc_bench/` — End-to-end raw-pixel Distracting DMControl (`DAVIS-2017`) 3-seed benchmark + HD videos
- `pusht_bench/` & `pusht_website/` — 4-regime closed-loop PushT benchmark + interactive 64-video HD HTML showcase
- `benchmarks/` & `proposals/` — Synthetic stress suites and 25-check adversarial red-team gauntlet

## Verification

```bash
python tests/test_psreg.py
python proposals/exploits/v2_caveat_attacks.py --target psreg.py
```
