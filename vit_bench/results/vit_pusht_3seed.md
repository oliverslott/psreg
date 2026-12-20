# Vision Transformer (`ViT-Tiny`, `D=384`, 5.5M Params) World-Model Benchmark on Official `lerobot/pusht`

- **Device:** `NVIDIA GeForce RTX 3080` | **Seeds:** `[0, 1, 2]` | **Steps:** `1200` | **Backbone:** From-scratch `ViT-Tiny` (`D=384`, 6 layers, 6 heads, `patch=12`, `bf16` SDPA, **ZERO pretrained weights**)
- **Dataset:** Official HuggingFace [`lerobot/pusht`](https://huggingface.co/datasets/lerobot/pusht) (Chi et al. human teleop demos: 165 train eps / 41 disjoint held-out test eps, `96x96` RGB)
- **Fairness Rule:** **ONE single default config** everywhere — `PSReg()` v2 (Haar–Stiefel sketched since `D=384 > 64`), canonical `SIGReg(0.08)`, canonical `VICReg(1, 1, 0.04)`.

## 3-Seed Results Table (Mean ± Std on 41 Held-Out Official Human-Demo Episodes)

| Regime | Method | Block Pos $R^2$ ↑ | Block Rot $R^2$ ↑ | Agent $R^2$ ↑ | Reward (IoU) $R^2$ ↑ | Action (BC) $R^2$ ↑ | Static Calib Leak ↓ | Sensor Noise Leak ↓ | 4-Step Roll ↑ | Step Time (`ms`) | Peak VRAM (`MB`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `camera_sensor_noise` | `SIGReg` | -0.122±0.000 | 0.014±0.028 | -0.091±0.000 | 0.610±0.025 | -0.093±0.000 | 0.288 | 0.005 | 0.691 | 74.8 ms | 2957 MB |
| `camera_sensor_noise` | `VICReg` | -0.122±0.000 | -0.002±0.022 | -0.091±0.000 | 0.665±0.147 | -0.093±0.000 | 0.400 | 0.019 | 0.801 | 80.6 ms | 2989 MB |
| `camera_sensor_noise` | **`PSReg v2`** | -0.122±0.000 | -0.006±0.000 | -0.091±0.000 | 0.890±0.004 | -0.093±0.000 | 0.218 | -0.001 | 0.464 | 90.3 ms | 2989 MB |
| `official_clean` | `SIGReg` | -0.129±0.011 | -0.004±0.043 | -0.070±0.030 | 0.541±0.135 | -0.093±0.000 | — | — | 0.227 | 79.4 ms | 2987 MB |
| `official_clean` | `VICReg` | 0.275±0.023 | 0.084±0.013 | 0.189±0.021 | 0.964±0.009 | 0.196±0.055 | — | — | 0.532 | 80.1 ms | 2988 MB |
| `official_clean` | **`PSReg v2`** | 0.431±0.028 | 0.217±0.008 | 0.281±0.033 | 0.976±0.004 | 0.295±0.038 | — | — | 0.225 | 91.4 ms | 2990 MB |
