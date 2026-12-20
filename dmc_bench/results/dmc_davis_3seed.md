# Distracting DeepMind Control Suite (DMC-GB / DAVIS-2017) — End-to-End Raw-Pixel Benchmark

- **Device:** `NVIDIA GeForce RTX 3080` | **Seeds:** `[0, 1, 2]` | **Steps:** `1200` | **Encoder:** From-scratch 4-stage Residual ConvNet (`84x84x3` RGB, **ZERO pretrained ImageNet weights**)
- **Natural Videos:** Authentic **DAVIS-2017** (`20` train videos, `10` disjoint held-out test videos)
- **Fairness Rule:** **ONE single default config** everywhere — `PSReg()` v2 (zero overrides), canonical `SIGReg(lambd=0.08)`, canonical `VICReg(1, 1, 0.04)`.

## Main Results Table (Mean ± Std Across Seeds, Evaluated on Unseen DAVIS-2017 Test Videos)

| Task / Regime | Method | Physics State $R^2$ (MLP) ↑ | State $R^2$ (Lin) ↑ | Reward $R^2$ ↑ | Unseen DAVIS BG Leak ↓ | Selectivity (`State-BG`) ↑ | 4-Step Rollout $R^2$ ↑ | Closed-Loop Return (/1000) ↑ | Eff. Rank |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cartpole-swingup` / `davis_stochastic` | `SIGReg` | -0.025±0.000 | -0.022±0.004 | 0.000±0.000 | -0.043±0.317 | 0.018±0.317 | -0.319±0.004 | 14.9±3.4 | 13.7 |
| `cartpole-swingup` / `davis_stochastic` | `VICReg` | -0.025±0.000 | -0.024±0.003 | 0.000±0.000 | -0.430±0.031 | 0.406±0.031 | -0.599±0.163 | 6.4±4.0 | 5.5 |
| `cartpole-swingup` / `davis_stochastic` | **`PSReg v2`** | 0.744±0.030 | 0.218±0.167 | 0.584±0.099 | -0.082±0.000 | 0.826±0.030 | 0.634±0.053 | 231.2±56.7 | 28.4 |
| `cartpole-swingup` / `davis_video` | `SIGReg` | -0.025±0.000 | -0.050±0.024 | -0.496±0.067 | 0.010±0.110 | -0.035±0.110 | 0.193±0.028 | 78.0±6.4 | 14.7 |
| `cartpole-swingup` / `davis_video` | `VICReg` | -0.025±0.000 | -0.046±0.006 | -0.341±0.038 | 0.434±0.049 | -0.458±0.049 | 0.291±0.018 | 101.9±24.5 | 18.6 |
| `cartpole-swingup` / `davis_video` | **`PSReg v2`** | 0.313±0.063 | 0.056±0.023 | 0.228±0.028 | 0.247±0.022 | 0.066±0.077 | 0.543±0.029 | 148.1±25.0 | 33.7 |
| `cartpole-swingup` / `clean` | `SIGReg` | 0.844±0.067 | 0.680±0.101 | 0.840±0.203 | — | 0.844±0.067 | 0.930±0.029 | 295.6±35.3 | 10.3 |
| `cartpole-swingup` / `clean` | `VICReg` | 0.944±0.001 | 0.818±0.024 | 0.991±0.001 | — | 0.944±0.001 | 0.956±0.001 | 316.8±33.4 | 32.1 |
| `cartpole-swingup` / `clean` | **`PSReg v2`** | 0.937±0.002 | 0.721±0.041 | 0.979±0.002 | — | 0.937±0.002 | 0.754±0.015 | 319.0±27.8 | 42.6 |
| `walker-walk` / `davis_stochastic` | `SIGReg` | -0.014±0.000 | -0.013±0.002 | -0.076±0.102 | -0.018±0.224 | 0.004±0.225 | -0.301±0.018 | — | 14.9 |
| `walker-walk` / `davis_stochastic` | `VICReg` | 0.376±0.023 | 0.321±0.042 | 0.155±0.149 | -0.088±0.000 | 0.463±0.023 | 0.287±0.018 | — | 19.1 |
| `walker-walk` / `davis_stochastic` | **`PSReg v2`** | 0.443±0.006 | 0.328±0.030 | 0.411±0.025 | -0.088±0.000 | 0.530±0.006 | 0.000±0.021 | — | 52.3 |
| `walker-walk` / `davis_video` | `SIGReg` | -0.014±0.000 | -0.014±0.000 | -0.074±0.050 | -0.077±0.197 | 0.063±0.197 | 0.211±0.138 | — | 14.8 |
| `walker-walk` / `davis_video` | `VICReg` | -0.014±0.000 | -0.014±0.000 | -0.004±0.000 | 0.466±0.017 | -0.479±0.017 | 0.353±0.051 | — | 18.7 |
| `walker-walk` / `davis_video` | **`PSReg v2`** | -0.014±0.000 | -0.014±0.000 | -0.344±0.092 | 0.383±0.019 | -0.397±0.019 | 0.311±0.036 | — | 23.2 |
| `walker-walk` / `clean` | `SIGReg` | 0.266±0.102 | 0.217±0.078 | 0.408±0.009 | — | 0.266±0.102 | 0.253±0.108 | — | 15.4 |
| `walker-walk` / `clean` | `VICReg` | 0.441±0.027 | 0.411±0.031 | 0.730±0.022 | — | 0.441±0.027 | 0.589±0.011 | — | 26.1 |
| `walker-walk` / `clean` | **`PSReg v2`** | 0.427±0.009 | 0.284±0.002 | 0.707±0.043 | — | 0.427±0.009 | 0.385±0.008 | — | 51.7 |
| `cheetah-run` / `davis_stochastic` | `SIGReg` | -0.001±0.000 | -0.001±0.000 | -0.001±0.000 | 0.007±0.239 | -0.008±0.239 | -0.335±0.015 | — | 13.8 |
| `cheetah-run` / `davis_stochastic` | `VICReg` | -0.001±0.000 | -0.001±0.000 | -0.001±0.000 | -0.093±0.291 | 0.093±0.291 | -0.396±0.159 | — | 6.0 |
| `cheetah-run` / `davis_stochastic` | **`PSReg v2`** | 0.581±0.022 | 0.570±0.024 | 0.342±0.034 | -0.075±0.000 | 0.657±0.022 | 0.137±0.062 | — | 37.3 |
| `cheetah-run` / `davis_video` | `SIGReg` | -0.001±0.000 | 0.002±0.000 | -0.001±0.000 | 0.081±0.156 | -0.082±0.156 | 0.116±0.112 | — | 13.5 |
| `cheetah-run` / `davis_video` | `VICReg` | -0.001±0.000 | -0.001±0.002 | -0.001±0.000 | 0.498±0.021 | -0.499±0.021 | 0.314±0.031 | — | 18.7 |
| `cheetah-run` / `davis_video` | **`PSReg v2`** | -0.001±0.000 | 0.038±0.013 | -0.001±0.000 | 0.437±0.028 | -0.437±0.028 | 0.289±0.004 | — | 24.1 |
| `cheetah-run` / `clean` | `SIGReg` | 0.328±0.073 | 0.314±0.083 | 0.336±0.087 | — | 0.328±0.073 | -0.040±0.686 | — | 7.3 |
| `cheetah-run` / `clean` | `VICReg` | 0.644±0.015 | 0.634±0.017 | 0.737±0.032 | — | 0.644±0.015 | 0.718±0.010 | — | 21.4 |
| `cheetah-run` / `clean` | **`PSReg v2`** | 0.740±0.002 | 0.713±0.006 | 0.850±0.014 | — | 0.740±0.002 | -0.370±0.450 | — | 47.0 |

## EMA Target-Encoder Ablation (`walker-walk` / `davis_stochastic`, `tau=0.99`, From-Scratch Pixels)

| Method | Physics State $R^2$ (MLP) ↑ | State $R^2$ (Lin) ↑ | Reward $R^2$ ↑ | Unseen DAVIS BG Leak ↓ | Selectivity ↑ | 4-Step Rollout $R^2$ ↑ | `z_std` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SIGReg` | -0.009±0.000 | -0.009±0.000 | -0.004±0.000 | 0.073±0.136 | -0.082±0.136 | -0.305±0.017 | 0.965 |
| `VICReg` | -0.009±0.000 | -0.009±0.001 | -0.004±0.000 | -0.070±0.224 | 0.061±0.224 | -0.284±0.017 | 0.936 |
| **`PSReg v2`** | 0.319±0.018 | 0.283±0.013 | 0.363±0.042 | -0.083±0.005 | 0.403±0.013 | -0.555±0.298 | 0.037 |
