# Predictable-Spread Regularization Benchmark Leaderboard

- **Device**: `NVIDIA GeForce RTX 3080`
- **Seeds**: `[0, 1, 2]`
- **Tasks**: `noisy_tv, rank1_trap, static_trap, static_trap_act, collapse_scale, visual_world, scaling`
- **Total Wall Time**: `1106.2s`
- **Mode**: Symmetric Online JEPA (NO EMA target encoder; EMA compatibility checked in Task 4C)

## Executive Summary

| Method | T1 `sig_r2` ↑ | T1 `noi_r2` ↓ | T1 `sel` ↑ | T2 `hard_r2` ↑ | T2 `sig_rank` ↑ | T3 `dyn_r2` ↑ | T3 `sta_r2` ↓ | T3a `dyn_r2` ↑ | T4 `esc_r2` ↑ | T4 `norm_rat` ≈1 | T5 `ball_r2` ↑ | T5 `tv_r2` ↓ | T6 `D4096 ms` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `VICReg` | 0.933 | 0.072 | 0.861 | 0.848 | 4.41 | 0.834 | 0.300 | 0.619 | 0.851 | 1.00 | 0.210 | -0.001 | 3.47 |
| `SIGReg` | 0.962 | 0.633 | 0.329 | 0.954 | 5.63 | 0.849 | 0.778 | 0.846 | 0.871 | 0.98 | 0.367 | 0.217 | 2.64 |
| `PSReg_DPCR` | 0.970 | 0.091 | 0.879 | 0.934 | 5.27 | 0.887 | 0.213 | 0.893 | 0.949 | 0.91 | 0.349 | -0.001 | 9.74 |
| `PSReg_SPRate` | 0.970 | 0.094 | 0.876 | 0.939 | 5.34 | 0.888 | 0.149 | 0.889 | 0.951 | 0.91 | 0.401 | -0.001 | 11.60 |

## Task 1 — Noisy-TV Nonlinear World (`noisy_tv`)
Target: `signal_r2 -> 1.0`, `noise_r2 -> 0.0`, high `signal_to_noise_selectivity`.

| Method | `signal_r2` (MLP) ↑ | `signal_r2_lin` ↑ | `noise_r2` (MLP) ↓ | `noise_r2_lin` ↓ | `selectivity` ↑ | `eff_rank` | `z_std` | `pred_r2` | `nan` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `VICReg` | 0.933±0.007 | 0.920±0.002 | 0.072±0.003 | 0.070±0.003 | 0.861±0.009 | 13.13±0.11 | 0.971 | 0.947±0.004 | 0 |
| `SIGReg` | 0.962±0.002 | 0.938±0.004 | 0.633±0.006 | 0.579±0.003 | 0.329±0.007 | 22.60±0.52 | 0.943 | 0.742±0.013 | 0 |
| `PSReg_DPCR` | 0.970±0.002 | 0.949±0.004 | 0.091±0.024 | 0.047±0.010 | 0.879±0.022 | 30.91±1.13 | 0.449 | 0.919±0.002 | 0 |
| `PSReg_SPRate` | 0.970±0.001 | 0.950±0.003 | 0.094±0.036 | 0.049±0.016 | 0.876±0.035 | 31.13±1.50 | 0.441 | 0.915±0.002 | 0 |

## Task 2 — Rank-1 / Easy-Clock Collapse Trap (`rank1_trap`)
Target: recover 8D `hard_signal_r2` & `signal_eff_rank -> 8`, NOT just `easy_clock_r2`, with low `noise_r2`.

| Method | `hard_signal_r2` (MLP) ↑ | `hard_lin` ↑ | `easy_clock_r2` | `noise_r2` ↓ | `signal_eff_rank` ↑ | `rec_dims` (/8) ↑ | `eff_rank` | `pred_r2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `VICReg` | 0.848±0.005 | 0.806±0.007 | 0.989±0.001 | -0.001±0.000 | 4.41±0.14 | 6.45±0.06 | 15.70±0.54 | 0.949±0.003 |
| `SIGReg` | 0.954±0.010 | 0.926±0.012 | 0.984±0.002 | 0.438±0.030 | 5.63±0.18 | 7.40±0.09 | 20.46±0.61 | 0.866±0.015 |
| `PSReg_DPCR` | 0.934±0.009 | 0.898±0.018 | 0.614±0.533 | -0.001±0.000 | 5.27±0.00 | 7.19±0.14 | 26.16±0.90 | 0.915±0.006 |
| `PSReg_SPRate` | 0.939±0.005 | 0.906±0.013 | 0.324±0.288 | -0.001±0.000 | 5.34±0.14 | 7.25±0.10 | 27.06±0.13 | 0.910±0.003 |

## Task 3A — Static-Identity Copy-Paste Trap, Action-Free (`static_trap`)
Target: high `dynamic_r2`, low `noise_r2`, high `dynamic_vs_static_ratio` (latent capacity D=12 < 8 dyn + 8 static).

| Method | `dynamic_r2` (MLP) ↑ | `dyn_lin` ↑ | `static_r2` (MLP) ↓ | `sta_lin` ↓ | `noise_r2` ↓ | `dyn/sta ratio` ↑ | `dyn-sta` ↑ | `eff_rank` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `VICReg` | 0.834±0.007 | 0.789±0.011 | 0.300±0.034 | 0.298±0.077 | -0.001±0.000 | 2.40±0.25 | 0.534±0.039 | 8.95±0.39 |
| `SIGReg` | 0.849±0.029 | 0.820±0.021 | 0.778±0.011 | 0.796±0.016 | 0.006±0.010 | 1.03±0.03 | 0.071±0.023 | 11.57±0.06 |
| `PSReg_DPCR` | 0.887±0.042 | 0.825±0.045 | 0.213±0.065 | 0.086±0.049 | -0.001±0.000 | 3.52±0.86 | 0.674±0.095 | 11.41±0.26 |
| `PSReg_SPRate` | 0.888±0.041 | 0.823±0.043 | 0.149±0.067 | 0.072±0.050 | -0.001±0.000 | 4.91±1.99 | 0.739±0.066 | 11.33±0.31 |

## Task 3B — Static-Identity Copy-Paste Trap, Action-Conditioned (`static_trap_act`)
Target: high `dynamic_r2`, low `noise_r2`, high `dynamic_vs_static_ratio` (latent capacity D=12 < 8 dyn + 8 static).

| Method | `dynamic_r2` (MLP) ↑ | `dyn_lin` ↑ | `static_r2` (MLP) ↓ | `sta_lin` ↓ | `noise_r2` ↓ | `dyn/sta ratio` ↑ | `dyn-sta` ↑ | `eff_rank` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `VICReg` | 0.619±0.087 | 0.543±0.097 | 0.307±0.019 | 0.316±0.018 | -0.001±0.001 | 1.73±0.19 | 0.312±0.075 | 7.28±0.65 |
| `SIGReg` | 0.846±0.048 | 0.825±0.048 | 0.701±0.056 | 0.717±0.047 | -0.001±0.001 | 1.13±0.15 | 0.145±0.104 | 11.73±0.03 |
| `PSReg_DPCR` | 0.893±0.003 | 0.855±0.006 | 0.112±0.072 | 0.071±0.048 | -0.001±0.001 | 6.16±2.18 | 0.781±0.071 | 11.64±0.02 |
| `PSReg_SPRate` | 0.889±0.005 | 0.851±0.010 | 0.157±0.079 | 0.088±0.040 | -0.001±0.001 | 4.89±2.32 | 0.732±0.077 | 11.57±0.01 |

## Task 4 — Early-Collapse Escape, Scale Stability & EMA Compatibility (`collapse_scale`)
Subtest A: 1e-4 head init. Subtest B: 1500 steps, no WD, no output LN. Subtest C: EMA target encoder (stop_grad).

| Method | A:`esc_sig_r2` ↑ | A:`esc_noi_r2` ↓ | A:`init_grad` | A:`nan` | B:`norm_ratio` ≈1 | B:`max_norm` | B:`scale_sig_r2` ↑ | C:`ema_sig_r2` ↑ | C:`ema_noi_r2` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `VICReg` | 0.851±0.074 | 0.013±0.023 | 0.063 | 0 | 1.00±0.02 | 8.03±0.01 | 0.948±0.014 | 0.955±0.002 | 0.764±0.002 |
| `SIGReg` | 0.871±0.015 | 0.101±0.016 | 0.058 | 0 | 0.98±0.02 | 7.81±0.01 | 0.974±0.004 | 0.904±0.015 | 0.737±0.004 |
| `PSReg_DPCR` | 0.949±0.003 | 0.127±0.072 | 42.069 | 0 | 0.91±0.04 | 6.91±0.14 | 0.975±0.005 | 0.983±0.002 | 0.314±0.019 |
| `PSReg_SPRate` | 0.951±0.007 | 0.097±0.038 | 49.885 | 0 | 0.91±0.04 | 6.40±0.07 | 0.974±0.006 | 0.974±0.006 | 0.174±0.022 |

## Task 5 — Visual Pixel World: Moving Balls + Static Wallpaper + TV Static (`visual_world`)
32x32x3 GPU-rendered frames, ConvNet encoder + MLP predictor. Target: high `ball_pos_r2` & `ball_vel_r2`, `tv_static_r2 -> 0.0`.

| Method | `ball_pos_r2` ↑ | `pos_lin` ↑ | `ball_vel_r2` ↑ | `vel_lin` ↑ | `tv_static_r2` ↓ | `tv_lin` ↓ | `bg_id_r2` | `ball-tv` ↑ | `eff_rank` | `z_std` | `pred_r2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `VICReg` | 0.294±0.256 | 0.320±0.259 | 0.126±0.153 | 0.139±0.154 | -0.001±0.000 | 0.002±0.004 | 0.357±0.007 | 0.211±0.191 | 16.11±2.84 | 0.973 | 0.983±0.009 |
| `SIGReg` | 0.707±0.242 | 0.614±0.263 | 0.028±0.049 | 0.009±0.011 | 0.217±0.150 | 0.178±0.127 | 0.234±0.023 | 0.150±0.268 | 23.18±0.47 | 0.942 | 0.660±0.045 |
| `PSReg_DPCR` | 0.443±0.035 | 0.375±0.173 | 0.254±0.220 | 0.242±0.210 | -0.001±0.000 | -0.001±0.000 | 0.137±0.046 | 0.349±0.127 | 30.53±12.60 | 0.553 | 0.872±0.165 |
| `PSReg_SPRate` | 0.502±0.053 | 0.414±0.120 | 0.301±0.179 | 0.264±0.202 | -0.001±0.000 | -0.001±0.000 | 0.032±0.079 | 0.402±0.063 | 35.10±12.30 | 0.705 | 0.894±0.120 |

## Task 6 — High-Dim Scaling & Numerical Stability (`scaling`, B=128)

| Method | D64 ms | D256 ms | D1024 ms | D4096 ms | D4096 MB | D64 NaN% | D4096 NaN% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `VICReg` | 2.40 | 3.32 | 3.30 | 3.47 | 12.1 | 0.00 | 0.00 |
| `SIGReg` | 2.48 | 2.92 | 2.53 | 2.64 | 22.9 | 0.00 | 0.00 |
| `PSReg_DPCR` | 8.06 | 8.64 | 8.59 | 9.74 | 24.1 | 0.00 | 0.00 |
| `PSReg_SPRate` | 9.27 | 9.10 | 9.25 | 11.60 | 24.1 | 0.00 | 0.00 |
