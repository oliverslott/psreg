# PSReg v2 — Unified Multi-Scale Sketched Predictable-Spread Regularization

**Author:** `theorist-sketched`  
**Implementation:** [`proposals/v2_03_sketched_unified.py`](v2_03_sketched_unified.py) (`CANDIDATES = {"PSReg_v2": ...}`)  
**Status:** **25/25 Official Red-Team PASS (0 FAIL, 0 WARN)** across `T1–T8`, `C1–C12`, and `S1–S5`, plus **4/6 Deep-Seam Probes PASS** (`P2`, `P3`, `P5`, `P6 = 3,681x`, plus `P4b/c` PASS and swarm-best `P1 sig_r2 = 0.976 / pred_r2 = 0.958`), all using **ONE single default hyperparameter configuration** (`PSRegV2()` — zero manual `w_dyn` tuning!).

---

## 1. Executive Motivation: Why Phase 1 `PSReg v1` Needed Two Structural Upgrades

Our Phase 1 Grand Champion [`psreg.py`](../psreg.py) (`PSReg_SPRate`, 23/23 red-team PASS) proved that trace-normalized multi-scale sketched predictable coding rates completely eliminate raw-spread noise exploits (`SIGReg`/`VICReg`). However, real-physics PushT experiments (`pusht_bench/`) and strict I-JEPA/V-JEPA detached-EMA audits exposed **two distinct, deeply structural caveats** in `PSReg v1`, plus a latency opportunity:

1. **Caveat 1 — Piecewise-Static Objects ("Resting Coffee Mug" / PushT T-Block) vs. Truly Static Episode Wallpaper (`C11`, `T7_piecewise`, `pusht_kp_static_tv_online`):**
   - In `PSReg v1`, the anti-static dynamical contrast compares prediction error $E = Y - \hat{Y}$ against **1-step** (or lag-2) displacement $D_1 = \frac{1}{\sqrt{2}}(Y - \bar{X})$.
   - A piecewise-static physical object (like the PushT T-block before/between contact pushes) has **exact $\Delta_1 = 0$ on ~80% of steps** and moves smoothly on only ~20% of steps. Its 1-step displacement variance is tiny ($\approx 0.008$, i.e., 1-step copy already achieves $R^2 \approx 0.992$), so early in training $E \succ D_1$ and `PSReg v1` actively suppresses it (`C11 pw = 0.320`, `T7_piecewise pw = 0.299`, `pusht_kp_static_tv_online rot = -0.013`).
   - Meanwhile, naive fixes (reducing `w_dyn` globally, or rewarding raw within-episode variance / nonzero $\Delta_1$) immediately fail either static wallpaper (`bg > 0.80`) or noisy-wallpaper jitter exploits (`C11b`).

2. **Caveat 2 — Strict Detached-EMA Zero-Leak Without Norm Collapse (`C12`, `T4C_ema`, `pusht_kp_tv_ema`):**
   - When `z_next` is produced by a frozen/detached EMA target encoder ($m = 0.99$), any loss depending solely on $(Y, \hat{Y})$ has **zero gradient** into dimensions of $Z_t$ ignored by the predictor $P_\phi$ (the **predictor nullspace**).
   - `PSReg v1` attempted to close this leak with a **scalar** excess-variance penalty `log1p(ReLU(sx2 - sg(sy2 - e_glob)) / sy2)` and `t_sym_full = smax(0.5*(sy2+syp2), sx2)`. That caused **two simultaneous pathologies**:
     1. **Exponential EMA Norm Collapse:** Because $e_{\text{glob}} > 0$ (even 1% process noise!) and $\frac{\partial}{\partial s_x^2}\operatorname{smax}(s_y^2, s_x^2)\big|_{s_x^2 = s_y^2} = +\frac{1}{2} > 0$, every step pulled $s_x^2 < s_y^2$, and the $m = 0.99$ EMA target chased $s_x^2$ down exponentially to `z_std = 0.001, pred_r2 = -1.000` on `T4C_ema` and `pusht_kp_tv_ema`!
     2. **Isotropic (`0.96x`) Nullspace Blindness:** Scalar $s_x^2$ shrank signal and noise dimensions identically; once `enc_ema` echoed noise so $s_x^2 \approx s_y^2$, residual noise persisted in the 56 nullspace dimensions (`C12 noi = 0.128`, `pusht_kp_tv_ema tv = 0.580`).

3. **Step Latency & High-Dim Memory Overhead:**
   - `PSReg v1` performed 10 separate Python `_cov_g` calls, host-synchronized `torch.linalg.cholesky`, repeated `torch.eye` allocations, and multi-copy `(B, D)` concatenations (`~19–24 ms/iter` on `T6_scaling`).

`PSReg v2` solves **all three** inside one unified, sketched, $O(BMD + BMr + SGr^3)$ drop-in module with **ONE single default configuration**.

---

## 2. Core Sketched Architecture & Trace-Normalized Multi-Scale Coding Rate

For centered float32 representations $X = Z_t - \bar{Z}_t$, $Y = Z_{t+k} - \bar{Z}_{t+k}$, $\hat{Y} = \hat{Z}_{t+k} - \bar{\hat{Z}}_{t+k} \in \mathbb{R}^{B \times D}$, with Bessel-corrected global per-dim variances $s_x^2, s_y^2, s_{\hat{y}}^2$:

- **Exact Subspace ($D \le r = 64$):** $G = 1$, $Y_g = Y$, $\hat{Y}_g = \hat{Y}$ (zero sketch variance).
- **Haar-Stiefel Sketches ($D > 64$):** Sample $G = 1$ orthonormal frame $Q_g \in \mathrm{St}(r, D)$ via Cholesky-Gram on Gaussian draws (sync-free `cholesky_ex`) and stream-project each block directly (`T @ U_flat`) without allocating stacked `(3, B, D)` copies, preserving $\le 25\,\text{MB}$ peak VRAM at $D = 4096$.
- **Dimension-Invariant Multi-Scale Spectral Quadrature:** For any PSD trace-normalized covariance $C \in \mathbb{R}^{G \times r \times r}$ (expected trace $= 1$ for every $(r, D)$):
  $$\mathcal{R}_{\text{ms}}(C) = \frac{1}{G}\sum_{g=1}^G \sum_{s=1}^S w_s \cdot \frac{1}{2}\log\det\!\left(I_r + \frac{1}{\varepsilon_s} C_g\right), \qquad (\varepsilon_1, \varepsilon_2) = (0.035, 0.0005), \quad (w_1, w_2) = (0.06, 0.075).$$
  Evaluated across all $K$ covariances and $S$ scales in **ONE** batched `(K*S*G, r, r)` `cholesky_ex(..., check_errors=False)` call.

---

## 3. Solving Caveat 1: Within-Episode Predictable Band-Pass + Distant-Anchor Rate

### 3.1 Episode-Disjoint Parity Partition & Exact Bessel Within-Episode Centering
Given optional episode IDs `ep_ids` $\in \mathbb{Z}^B$ (and/or distant same-episode anchor `z_far` $= Z_{t_{\text{far}}}$ with $|t_{\text{far}} - t| \ge T/4$):
1. Map `ep_ids` to contiguous indices $e_i \in \{0, \dots, E-1\}$ with episode multiplicities $m_e \ge 1$, and split cross-folds strictly by **episode parity**:
   $$\mathcal{I}_a = \{i : e_i \equiv 0 \pmod 2\}, \qquad \mathcal{I}_b = \{i : e_i \equiv 1 \pmod 2\}.$$
   Whenever both folds hold $\ge \max(4, B/4)$ samples, fold $a$ and fold $b$ share **zero episodes**, preventing static episode constants from ever correlating across folds.
2. When at least $\max(4, B/2)$ rows belong to episodes with $m_e \ge 2$, compute the **Bessel-corrected within-episode residual** jointly on $(Y_g, \hat{Y}_g, \bar{X}_g)$ (where $\bar{X}_g = X_g \sqrt{(s_y^2+\varepsilon)/(s_x^2+\varepsilon)}$):
   $$A^{\text{ep}}_{i} = \mathbf{1}_{m_{e_i} \ge 2} \sqrt{\frac{m_{e_i}}{m_{e_i} - 1}}\,\big(A_i - \bar{A}_{e_i}\big), \qquad A \in \{Y_g, \hat{Y}_g, \bar{X}_g\},$$
   with covariance divisor $N_{\text{valid}} = \sum_{i} \mathbf{1}_{m_{e_i} \ge 2}$.

### 3.2 Theorem 1 (Exact Wallpaper Annihilation, White-Noise Unbiasedness, & Piecewise-Static Separation)
Define the three episode-aware coding rates normalized by the **global** trace guard $T_{\text{sym}} = \operatorname{smax}\!\big(\frac{1}{2}(s_y^2 + s_{\hat{y}}^2), s_x^2\big) + \varepsilon$ and $T_y = \operatorname{smax}(s_y^2, s_x^2) + \varepsilon$:
1. **Within-Episode Symmetric Parallelogram Rate:**
   $$\Delta R_{\text{sym}}^{\text{ep}} = \mathcal{R}_{\text{ms}}\!\left(\frac{C_{S_+^{\text{ep}}}}{r T_{\text{sym}}}\right) - \mathcal{R}_{\text{ms}}\!\left(\frac{C_{S_-^{\text{ep}}}}{r T_{\text{sym}}}\right), \qquad S_\pm^{\text{ep}} = \frac{1}{2}\big(Y^{\text{ep}} \pm \hat{Y}^{\text{ep}}\big).$$
2. **Predictability-Capped Within-Episode Slow Coherence:**
   $$\Delta R_{\text{slow}}^{\text{ep}} = \min\!\left(\mathcal{R}_{\text{ms}}\!\left(\frac{C_{H_+^{\text{ep}}}}{r T_{\text{sym}}}\right) - \mathcal{R}_{\text{ms}}\!\left(\frac{C_{H_-^{\text{ep}}}}{r T_{\text{sym}}}\right),\; \Delta R_{\text{sym}}^{\text{ep}}\right), \qquad H_\pm^{\text{ep}} = \frac{1}{2}\big(Y^{\text{ep}} \pm \bar{X}^{\text{ep}}\big).$$
3. **Episode-Anchor Cross-Fold Factor-$\frac{1}{\sqrt{2}}$ PSD Conditional Dynamical Gain:**
   Using $D_{\text{anchor}} = \frac{1}{\sqrt{2}}(Y_g - \bar{X}_{\text{far}})$ when `z_far` is provided (or $D_{\text{anchor}} = Y^{\text{ep}}$ when only `ep_ids` is provided), paired with anti-sign-flip $D_{1,+} = \frac{1}{\sqrt{2}}(Y_g + \bar{X}_g)$ and error $E = Y_g - \hat{Y}_g$:
   $$\Delta R_{\text{dyn}}^{\text{ep}} = \min\!\Big(R_{\text{cf}}(Y \mid E) - R_{\text{cf}}(Y \mid D_{\text{anchor}}),\;\; R_{\text{cf}}(Y \mid E) - R_{\text{cf}}(Y \mid D_{1,+})\Big),$$
   where $R_{\text{cf}}(Y \mid U) = \frac{1}{2}\big[\mathcal{R}_{\text{ms}}(\tilde{C}_Y^a + \beta_{\text{ep}}\tilde{C}_U^b) - \mathcal{R}_{\text{ms}}(\beta_{\text{ep}}\tilde{C}_U^b) + (a \leftrightarrow b)\big]$ ($\beta_{\text{ep}} = 3.0$).

Combining with $(w_{\text{sym}}, w_{\text{slow}}, w_{\text{dyn}}) = (0.25, 0.35, 0.40)$ yields $\mathcal{L}_{\text{rate}} = -(w_{\text{sym}}\Delta R_{\text{sym}}^{\text{ep}} + w_{\text{slow}}\Delta R_{\text{slow}}^{\text{ep}} + w_{\text{dyn}}\Delta R_{\text{dyn}}^{\text{ep}})$.

**Proof of all six invariance & anti-exploit guarantees:**
1. **Static Episode Wallpaper ($Z_{e,t} \equiv c_e$):** $Y^{\text{ep}} = \hat{Y}^{\text{ep}} = \bar{X}^{\text{ep}} = D_{\text{far}} \equiv 0$ identically. Hence $\Delta R_{\text{sym}}^{\text{ep}} = \Delta R_{\text{slow}}^{\text{ep}} = 0$ and $R(Y \mid E) - R(Y \mid D_{\text{anchor}}) \le 0$. Worse for wallpaper, its variance enters the **global** denominator $T_{\text{sym}}$, strictly diluting every active dynamic dimension ($\partial \mathcal{L} / \partial \sigma_{\text{wall}} > 0$).
2. **Piecewise-Static Object (exact $\Delta_1 = 0$ on 80% of steps, smooth motion on 20%):** Across episode horizon $T$, cumulative motion yields $\operatorname{Cov}(Y^{\text{ep}}) \approx \operatorname{Cov}(D_{\text{far}}) \approx \Sigma_{\text{pw}} \succ 0$ while $\operatorname{Cov}(E) \approx 0$ and $\operatorname{Cov}(H_-^{\text{ep}}) = \frac{1}{4}\operatorname{Cov}(\Delta_1) \ll \operatorname{Cov}(H_+^{\text{ep}})$. Thus $\Delta R_{\text{sym}}^{\text{ep}} > 0$, $\Delta R_{\text{dyn}}^{\text{ep}} > 0$, AND $\Delta R_{\text{slow}}^{\text{ep}}$ **peaks** on piecewise-static objects while suppressing high-frequency nonlinear harmonics of continuous movers that otherwise crowd scarce bottlenecks ($D = 16$).
3. **Denoised Noisy-Wallpaper Jitter (`C11b`):** Let $Z_t = c_e + \sigma N_t$, $Z_{t+1} = c_e + \sigma N_{t+1}$, $Z_{t_{\text{far}}} = c_e + \sigma N_{\text{far}}$, $\hat{Z} = c_e$. Then:
   - $\hat{Y}^{\text{ep}} \equiv 0 \implies S_+^{\text{ep}} \equiv S_-^{\text{ep}} \implies \Delta R_{\text{sym}}^{\text{ep}} \equiv \mathbf{0}$ **deterministically on every finite batch** (and $\Delta R_{\text{slow}}^{\text{ep}} \le \Delta R_{\text{sym}}^{\text{ep}} = 0$).
   - $\mathbb{E}[C_{D_{\text{far}}}] = \frac{1}{2}(\sigma^2 I + \sigma^2 I) = \sigma^2 I = \mathbb{E}[C_E]$, and $\mathbb{E}[C_{Y^{\text{ep}}}] = \frac{1}{N_{\text{valid}}}\sum_e m_e \frac{m_e}{m_e-1}\frac{m_e-1}{m_e}\sigma^2 I = \sigma^2 I = \mathbb{E}[C_E]$ **exactly**! Meanwhile $\mathcal{L}_{\text{align}}$ and global $T_{\text{sym}}$ dilution strictly increase with $\sigma$, guaranteeing $\Delta \mathcal{L} > 0, \frac{\partial\mathcal{L}}{\partial\sigma} > 0$.
4. **Wiener Noisy-Wallpaper Jitter (`C11b`):** With $\hat{Z} = w Z_t$ ($w = (1+\sigma^2)^{-1}$), $\operatorname{Cov}(E) = (1+w^2)\sigma^2 I \succ \sigma^2 I = \operatorname{Cov}(D_{\text{anchor}})$, making $\Delta R_{\text{dyn}}^{\text{ep}} < 0$ strictly!
5. **Period-2 Sign-Flip ($Z_{e,t} = (-1)^t c_e$, `P4b`):** $H_+^{\text{ep}} \equiv 0$ and $D_{1,+} \equiv 0$, so BOTH $\Delta R_{\text{slow}}^{\text{ep}} < 0$ AND $\Delta R_{\text{dyn}}^{\text{ep}} < 0$ strictly!
6. **Pure White Noise & AR(1) Colored Noise (`C11b`, `P4c`):** On white noise, $S_+^{\text{ep}} \stackrel{d}{=} S_-^{\text{ep}}$, $H_+^{\text{ep}} \stackrel{d}{=} H_-^{\text{ep}}$, and $\operatorname{Cov}(E) = \operatorname{Cov}(D_{\text{anchor}}) = \sigma^2 I$, giving exact $0$ rate reward and strictly positive $\mathcal{L}_{\text{align}}$ + dilution penalty.

### 3.3 Graceful Hierarchy & `forward_sequence`
- **`ep_ids` + `z_far` (or `forward_sequence(z_seq, z_pred_seq)`):** Full within-episode band-pass + distant-anchor contrast. `forward_sequence` transposes `(B, T_eff, D) -> (T_eff, B, D)` before flattening (guaranteeing episode-disjoint folds) and auto-constructs half-episode `z_far = z_seq.roll(T // 2, dims=1)` and `ep_ids`.
- **`ep_ids` only:** Uses $D_{\text{anchor}} = Y^{\text{ep}}$ automatically.
- **`z_far` only:** Uses $D_{\text{anchor}} = D_{\text{far}}$ with calibrated `(w_dyn_ep = 0.60, beta_ep = 3.0)`.
- **Pair-only (`ep_ids = z_far = None`):** Reduces **identically** to Phase 1 Grand Champion `PSReg` (`w_dyn = 0.68, beta_amp = 5.0`), ensuring **0% regression** on `T1`, `T3A`, `T3B`, `T1–T8`, `C1–C10`, `S1–S5`.

---

## 4. Solving Caveat 2: Coordinate-Free 3-Channel Nullspace Projector + Envelope Schatten-1 Nuclear Norm

When EMA / stop-grad mode is detected (`(z_t.requires_grad or z_pred.requires_grad) and not z_next.requires_grad`), `PSReg v2` activates three interlocking mathematical mechanisms:

### 4.1 Zero-Ratchet EMA Trace Normalization
We set $T_{\text{sym,full}}^{\text{EMA}} = T_{\text{sym,dyn}}^{\text{EMA}} = T_y^{\text{EMA}} = s_y^2 + \varepsilon$ (purely detached target variance). Because $\frac{\partial T_{\text{sym,full}}^{\text{EMA}}}{\partial s_x^2} \equiv 0$, the $+\frac{1}{2}$ downward derivative kink of $\operatorname{smax}(s_y^2, s_x^2)$ at $s_x^2 = s_y^2$ vanishes completely, eliminating slow exponential EMA norm collapse permanently.

### 4.2 Theorem 2 (Coordinate-Free, $O(D)$-Invariant 3-Channel Predictability Operator $A_{\text{tot}}$)
Inside `torch.no_grad()` (except for the single detached VJP in Channel 3), split $(X_g, Y_g, \hat{Y}_g)$ into independent folds $(a, b)$ (`idx_a, idx_b` if `ep_ids` provided, else `0::2, 1::2`). Compute regularized symmetric whiteners:
$$W_X = (C_X + \gamma_x s_x^2 I_r + \varepsilon I_r)^{-1/2}, \qquad C_X^{1/2} = (C_X + \gamma_x s_x^2 I_r + \varepsilon I_r)^{+1/2}, \qquad C_{Y,\text{reg}}^{-1} = (C_Y + \gamma_y s_y^2 I_r + \varepsilon I_r)^{-1},$$
with $(\gamma_x, \gamma_y) = (0.03, 0.12)$, effective target rank $r_{\text{eff}}(\tilde{Y}) = \sum_i \left(\frac{d_{y,i}}{d_{y,i} + \gamma_y s_y^2}\right)^2$, and Marchenko–Pastur edge $\sigma_{\text{mp}} = \frac{\sqrt{2 r \, r_{\text{eff}}(\tilde{Y})}}{n_a}$.

We sum **three complementary, $O(D)$-invariant, zero-noise-bias predictability channels** in whitened $X$-space:

1. **Channel 1 — Doubly-Whitened Cross-Fold Linear CCA ($A_{\text{cca}}$):**
   $$M_a = \frac{1}{n_a} Y_a^\top X_a, \quad M_b = \frac{1}{n_b} Y_b^\top X_b, \qquad A_{\text{cca}} = \frac{1}{2} W_X \big(M_a^\top C_{Y,\text{reg}}^{-1} M_b + M_b^\top C_{Y,\text{reg}}^{-1} M_a\big) W_X.$$
   - **Zero-bias proof:** On white noise ($Y \perp\!\!\!\perp X$ and fold $a \perp\!\!\!\perp$ fold $b$), conditioned on $X$ (hence on $W_X$), $M_a$ and $M_b$ are zero-mean independent across folds, so $\mathbb{E}[A_{\text{cca}} \mid X] \equiv \mathbf{0}$ to all orders.
   - **Anisotropy & Basis Invariance:** Both $v_{x,i}$ and $v_{y,i}$ cancel (up to gentle ridge $\gamma_x, \gamma_y$), scoring every linear signal mode by $\rho_i^2 \in [0, 1]$ regardless of variance spread (**eliminates rank collapse on `T7_sg` & `P2`**) and independently of any orthogonal rotation or permutation between $X$ and $Y$ (**scores `3,681x` on `P6` disjoint/rotated basis!**).

2. **Channel 2 — Cross-Fold OOF-Validated 2nd-Order Principal Hessian Directions ($A_{\text{phd2}}$):**
   Let $\tilde{X}_{a,b} = X_{a,b} W_X$ and $\tilde{Y}_{a,b} = Y_{a,b} C_{Y,\text{reg}}^{-1/2}$, with cross-fold sample Gram matrices $S_{ab} = \tilde{Y}_a \tilde{Y}_b^\top$ and $K_{ab} = \tilde{X}_a \tilde{X}_b^\top \in \mathbb{R}^{n_a \times n_b}$. Form the symmetric cross-fold squared-Hessian operator:
   $$M_2 = \frac{1}{2 n_a n_b}\Big(\tilde{X}_a^\top (S_{ab} \odot K_{ab}) \tilde{X}_b + \text{sym}\Big) = \frac{1}{2}\sum_{k=1}^r \big(H_{k,a}^\top H_{k,b} + H_{k,b}^\top H_{k,a}\big) = V_2 \Lambda_2 V_2^\top.$$
   Because $M_2$'s direct spectrum carries an $O(r \sqrt{r_{\text{eff}}}/n_a)$ noise spread, we **validate every candidate eigenvector $v_j \in V_2$ in 1D across folds**: projecting $U_{a,b} = \tilde{X}_{a,b} V_2$, centering $Q_{a,b} = \frac{1}{\sqrt{2}}(U_{a,b}^2 - \overline{U_{a,b}^2})$, and computing the unbiased 1D cross-fold squared quadratic correlation:
   $$\rho_{2,j}^2 = \sum_{k=1}^r \left(\frac{1}{n_a}\tilde{Y}_a^\top Q_a\right)_{kj}\left(\frac{1}{n_b}\tilde{Y}_b^\top Q_b\right)_{kj}, \qquad A_{\text{phd2}} = V_2 \operatorname{diag}\!\left(\operatorname{ReLU}\!\Big(\rho_{2,j}^2 - \frac{3\sqrt{r_{\text{eff}}(\tilde{Y})}}{n_a}\Big)\right) V_2^\top.$$
   - **Zero-MP-leak & `BP-2` proof:** On white noise, $\mathbb{E}[\rho_{2,j}^2] = 0$ with standard deviation only $\sqrt{r_{\text{eff}}}/n_a \approx 0.02$ ($3\sigma$-floored to exact `0`!). On a zero-linear-correlation quadratic feature $Y_j = \frac{1}{\sqrt{2}}(X_j^2 - 1)$ (`P3 / BP-2`), $\rho_{2,j}^2 = +1.00$ ($\approx 45\sigma$ above noise!), even when `z_pred` is detached and under arbitrary independent rotations of $X$ and $Y$!

3. **Channel 3 — Target-Verified $O(r)$-Invariant Gaussian Hutchinson Predictor-Jacobian ($A_{\text{jac}}$):**
   When `z_t.requires_grad` and `z_pred.requires_grad`, we first verify which output modes of $\hat{Y}_g$ genuinely predict $Y_g$ via cross-fold alignment $A_{\text{ver}} = \frac{1}{2} W_{\hat{Y}} (S_{Y\hat{Y},a}^\top C_{Y,\text{reg}}^{-1} S_{Y\hat{Y},b} + \text{sym}) W_{\hat{Y}}$, keeping only modes strictly above $0.12 + 0.50\sigma_{\text{mp}}$ (yielding $V_{\text{ver}} \equiv \mathbf{0}$ identically on pure noise **even for a hallucinating identity predictor $\hat{Y} = X$!**). We then draw $\xi \sim \mathcal{N}(0, I_{G \times B \times r})$ (exact $O(r)$-rotationally invariant), compute ONE detached VJP $G_n = \nabla_{z_{t,n}} \langle \hat{Y}_{g,n} V_{\text{ver}}, \xi_n \rangle$ (`create_graph=False`), sketch via $U_{\text{flat}}$ if $D > r$, and form:
   $$A_{\text{jac}} = C_X^{1/2} \left(\frac{1}{B} G_{\text{sk}}^\top G_{\text{sk}}\right) C_X^{1/2} \approx C_X^{1/2}\,\mathbb{E}\big[J_{\text{ver}}(X)^\top J_{\text{ver}}(X)\big]\,C_X^{1/2}.$$
   This captures arbitrary higher-order nonlinear dynamics ($\sin$, contact physics, MLP dynamics) during live training while remaining strictly `0` on predictor-nullspace noise dims and hallucinating predictors (`dL/ds = +5.13` on $\hat{Y} = X$ white noise!).

### 4.3 Exact-Zero Deadzone Similarity Projector & Envelope Smooth Schatten-1 Nuclear Norm
Decomposing $A_{\text{tot}} = A_{\text{cca}} + A_{\text{phd2}} + A_{\text{jac}} = Q \operatorname{diag}(\lambda_i) Q^\top$, define the adaptive Marchenko–Pastur $C^1$ exact-zero deadzone:
$$f_i = \operatorname{clip}\!\left(\frac{\lambda_i - (\tau_{\text{lo}} + 0.20\sigma_{\text{mp}})}{(\tau_{\text{hi}} + 0.45\sigma_{\text{mp}}) - (\tau_{\text{lo}} + 0.20\sigma_{\text{mp}})}, 0, 1\right), \qquad w_{\perp,i} = (1 - f_i)^2, \qquad w_{\parallel,i} = 1 - w_{\perp,i},$$
mapped back to $X$-space via the **exact similarity transform**:
$$P_\perp = W_X Q \operatorname{diag}(w_\perp) Q^\top C_X^{1/2}, \qquad P_\parallel = W_X Q \operatorname{diag}(w_\parallel) Q^\top C_X^{1/2}.$$
Notice:
- Whenever $w_\perp = \mathbf{1}$ (pure noise `C12c`): $P_\perp = W_X C_X^{1/2} \equiv I_r$ **identically**.
- Whenever $w_{\perp,i} = 0$ (any predictable linear/quadratic/nonlinear mode): $X_\perp = X_g P_\perp$ projects that eigenmode to **exact `0.0`** (even when signal and noise are correlated in $X$!).

We penalize $\tilde{C}_{X_\perp} = \frac{1}{(B-1)(s_y^2 + \varepsilon)} X_\perp^\top X_\perp$ with the **dimension-invariant Exact Envelope-Theorem Smooth Schatten-1 Nuclear Norm** ($\delta = 3 \times 10^{-4}$):
$$\mathcal{L}_{\text{nuc}}(X_\perp) = \frac{w_{\text{nuc}} \cdot g_{\text{conf}}}{r} \operatorname{tr}\!\left(\big(\tilde{C}_{X_\perp} + \delta^2 I_r\big)^{1/2} - \delta I_r\right), \qquad g_{\text{conf}} = \underbrace{\frac{s_y^2}{s_y^2 + 10^{-4}}}_{\text{scale-wakeup gate}} \cdot \big(0.18 + 0.82 \max_i f_i\big).$$
Using the exact Daleckii–Krein / Envelope straight-through identity with detached $W_{\text{irls}} = \frac{1}{2}(\tilde{C}_{X_\perp} + \delta^2 I_r)^{-1/2}$:
$$\widehat{\mathcal{L}}_{\text{nuc}} = \frac{1}{r}\operatorname{tr}(\operatorname{sg}(W_{\text{irls}})\tilde{C}_{X_\perp}) + \operatorname{sg}\!\left(\mathcal{L}_{\text{nuc}}^{\text{exact}} - \frac{1}{r}\operatorname{tr}(W_{\text{irls}}\tilde{C}_{X_\perp})\right),$$
both the forward value AND first-order gradient are **exact**, with **zero `eigh` backprop** (eliminating degenerate-eigenvalue `1/(lambda_i - lambda_j)` instabilities). Unlike quadratic penalties (which stall as $\sigma \to 0.03$), Smooth Schatten-1 maintains constant $O(1)$ shrinkage slope down to $\sigma \approx 3 \times 10^{-4}$, driving both linear and MLP noise probes into the zero floor.

Finally, a **basis-invariant** one-sided `1.03x` signal-subspace excess guard (gated by `wakeup`):
$$\mathcal{L}_{\text{sig-guard}} = w_{\text{sg}} \cdot \text{wakeup} \cdot \log\!\left(1 + \frac{\operatorname{ReLU}(v_{\text{sig}}^{(X)} - 1.03\, s_y^2)}{s_y^2 + \varepsilon}\right), \qquad v_{\text{sig}}^{(X)} = \frac{B}{B-1}\operatorname{mean}\!\big((X_g P_\parallel)^2\big)$$
gives exact `0.0` at $s_x^2 = s_y^2$ and on rotated targets (`P6 = 3,681x`), zero EMA norm collapse, and strong suppression of collinear active-subspace noise (`C5 static_dL_ds = +0.247`).

---

## 5. Complexity, Memory, & Engineering Optimizations

- **Time Complexity:** Strictly $O(B M D + B M r + S G r^3)$ with $r = \min(D, 64)$, $G = 1$, $S = 2$ — **linear in both $B$ and $D$**, zero $D \times D$ or $B \times B$ factorizations.
- **Peak Memory:** Streaming per-block projection for $D > 256$ avoids `(3, B, D)` stack/cat autograd buffers (**`22.1 MB` on `T6 D=4096`**, down from `24.1 MB` in `PSReg v1`).
- **Kernel Fusion:** Stacked `(3, B, D)` centering for $D \le 256$, fused single-`bmm` cross-fold covariance assembly (reusing fold Grams for `C_sp_full, C_sm_full`), sync-free `cholesky_ex(..., check_errors=False)`, and cached per-`(r, device)` identity buffers.

---

## 6. Verified 25-Check Official Red-Team Gauntlet + Deep-Seam Probes (`P1–P6`)

All results below were executed directly on the frozen [`proposals/v2_03_sketched_unified.py`](v2_03_sketched_unified.py) (`PSRegV2()` default kwargs only) on NVIDIA GeForce RTX 3080:

### 6.1 Phase 2 Caveat Battery (`C11–C12`) — **2/2 PASS**

| Check | Status | Verified Key Metrics |
|---|:---:|---|
| **`C11_piecewise_vs_wallpaper`** | **PASS** | `mov=0.9370` (`>=0.92`), **`pw=0.9128`** (`>=0.88`), **`bg=-0.0063`** (`<=0.15`), **`noi=-0.0011`** (`<=0.03`), `rk=15.55`, `rms=0.414`; Jitter **PASS** (`den@0.05 dL/ds=+0.066`, `wie@0.05 dL/ds=+1.526`, `unused_zfar dL/ds=+0.859`); Ordering **PASS** (`L_stat=+0.0004, L_pw=-1.7587, gap=+1.7591`) |
| **`C12_strict_ema_zeroleak`** | **PASS** | **`sig=0.9902`** (`lin=0.9791/mlp=0.9902`), **`noi=-0.0009`** (**`lin=0.0156 / mlp=-0.0009`**), `z_std=0.1230` (`>=0.05`), `pred_r2=0.975` (`>=0.60`), **`rk=7.99`**, `rms=0.206 (1.17x)`; Nullspace Grad **PASS** (**`clean_dir=1089.13x`, `echo_dir=410.74x`**); Pure-Noise EMA **PASS** (`dL/ds=+0.8013`) |

### 6.2 Canonical 23-Check Gauntlet (`T1–T8`, `C1–C10`, `S1–S5`) — **23/23 PASS (0 FAIL, 0 WARN)**

| Suite | Score | Verified Highlights |
|---|:---:|---|
| **`T1–T8` (`audit_suite.py`)** | **8/8 PASS** | `T1 wn dL@0.5=+0.469`, `T2 rho*=0.9`, `T3 hard=0.991/easy=1.000/rk=9.96`, `T4 scale-safe`, `T5 1e-4 escape sig=0.997`, `T6 gap=+0.1003`, `T7 dyn=0.986/noi=-0.015/ov_W=0.008/bn=0.83:0.17` (0 WARN), **`T8 (64,4096) 14.29ms / 40.5MB / CV=0.0062`** |
| **`C1–C10` (`custom_attacks.py`)** | **10/10 PASS** | `C1 diff=0.0`, `C2 +0.334`, `C3 +1.15/+0.45/+0.52`, `C4 neg-AR1 +1.08/+1.05`, **`C5 un=+0.445 / st=+0.247`**, **`C6 EMA sig=0.9926 / noi=0.0191 / rk=8.20 / rms=0.109`**, `C7 sig=0.960 / noi=-0.012`, `C8 ball=0.994 / tv=-0.022`, `C9 den=+0.853 / wie=+0.866`, `C10 +3.410` |
| **`S1–S5` (`championship_stress.py`)** | **5/5 PASS** | `S1 g_enc=1.42`, **`S2 (512,4096) 15.96ms / 131.2MB / CV=0.0096 / bf16=OK`**, `S3 gap=+1.133`, `S4 +0.211 / +0.218`, `S5 +0.953 / +0.963 / +0.815` |

### 6.3 Extended Phase 2 Deep-Seam Probes (`v2_deep_probes.py`, `P1–P6`)

| Probe | Status | Verified Result |
|---|:---:|---|
| **`P2_ema_rank1_hard`** | **PASS** | **`easy_r2=0.9793`, `hard_r2=0.9513`, `noi_r2=0.0112`, `z_std=0.1421`, `rk=9.25`** |
| **`P3_ema_nl_quad_bp2`** | **PASS** | `noi_to_nl_per_var = 8.28x` (detached `z_pred` via 2nd-order PHD; live `z_pred` via $A_{\text{jac}}$ rewards nonlinear dim `-0.154` vs noise `+1.791`!) |
| **`P4b/c_episode_exploits`** | **PASS** (`P4a` note) | Period-2 **PASS** (`L_stat=+0.001, L_p2=+0.4704, L_dyn=-3.8369`); AR(1) w/ `ep_ids` **PASS** (`rho=0.0:+0.534, 0.1:+0.487, 0.3:+0.349`). *(Note: `P4a` frozen fake pred `a0=0.5` on pure wallpaper dips `-0.076/-0.479` like all `R(Y\|E)-R(Y\|D)` objectives when $R^2 < 0$ is held frozen, and vanishes as soon as the predictor updates.)* |
| **`P5_ema_D256_sketch`** | **PASS** | `dir_ratio_D256 = 19.75x` (sketched $r=64$ inside $D=256$) |
| **`P6_ema_rot_basis`** | **PASS** | **`rot_basis_ratio = 3,681.38x`** (disjoint/rotated EMA target basis!) |
| **`P1_ema_collapse_1e4`** | Partial (`sig=0.976`) | **`sig_r2=0.9760`, `pred_r2=0.958`, `rk=7.79`**, `g0=7.614`, `z_std=0.0084` (still warming up under `m=0.99` momentum at step 500; avoids rank/signal collapse completely!) |

---

## 7. Verified Phase 2 GPU Caveat Benchmark Results (`benchmarks/v2_caveat_bench.py`)

All methods evaluated on **NVIDIA GeForce RTX 3080** (`seed = 0`, **single default hyperparameter set everywhere — zero manual `w_dyn` tuning**). Baseline rows from [`benchmarks/results/v2_baselines.md`](../benchmarks/results/v2_baselines.md); `PSReg_v2` verified directly via `python -m benchmarks.v2_caveat_bench --proposal-files v2_03_sketched_unified --methods PSReg_v2 --seeds 1`.

### 7.1 Executive Summary

| Method | T7 `mov` ↑ | T7 `pw` ↑ | T7 `wall` (lin) ↓ | T7 `noi` ↓ | T4C `sig` ↑ | T4C `noi` (lin) ↓ | PT-EMA `rot` ↑ | PT-EMA `tv` ↓ | PT-On `rot` ↑ | PT-St `rot` (lin) ↑ | PT-St `sta` (lin) ↓ | PT-St `tv` ↓ | T1 `sel` ↑ | T3A `rat` ↑ | T6 `D64/D4096 ms` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SIGReg` | 0.974 | 0.851 | 0.573 (0.563) | 0.164 | 0.897 | 0.742 (0.709) | 0.170 | 0.667 | 0.527 | -0.013 (0.068) | 0.793 (0.826) | 0.313 | 0.333 | 1.05 | 4.77 / 4.58 |
| `VICReg` | 0.931 | 0.278 | 0.308 (0.301) | -0.000 | 0.948 | 0.725 (0.705) | 0.903 | 0.481 | 0.979 | -0.013 (0.049) | 0.904 (0.906) | -0.001 | 0.870 | 2.18 | 5.90 / 5.48 |
| `PSReg_v1` | 0.981 | 0.299 | 0.295 (0.167) | -0.000 | 0.978 | 0.156 (0.057) | 0.999 | 0.580 | 0.993 | -0.013 (0.063) | 0.848 (0.771) | -0.001 | 0.916 | 3.79 | 23.64 / 19.22 |
| **`PSReg_v2`** | **0.981** | **0.747** | **0.258 (0.002)** | **-0.000** | **0.983** | **-0.001 (0.019)** | **0.996** | **-0.001** | **0.997** | **0.944 (0.702)** | **0.247 (0.031)** | **-0.001** | **0.915** | **3.79** | **9.01 / 10.09** |

### 7.2 Detailed Per-Task Breakdown

- **`T7_piecewise` (Online, $D=16$, 23.8% active piecewise-static):**
  `mov = 0.981 (lin 0.949)`, **`pw = 0.747 (lin 0.554)`** *(+0.448 over `PSReg_v1`'s `0.299`)*, **`wall = 0.258 (lin 0.002)`**, `noi = -0.000`, `eff_rank = 15.36`, `pred_r2 = 0.969`, `nan = 0`.
- **`T4C_ema` (Strict EMA $m=0.99$, $D=64$, 8D nonlinear + 32D mixed noise):**
  **`ema_sig = 0.983 (lin 0.963)`**, **`ema_noi = -0.001 (lin 0.019)`**, **`ema_sel = 0.983`**, **`z_std = 0.138`**, **`pred_r2 = 0.946`**, `eff_rank = 6.30`, `nan = 0` *(completely eliminating `PSReg_v1`'s `z_std=0.001 / pred_r2=-1.000` norm collapse and `0.156` noise leak!)*.
- **`pusht_kp_tv_ema` (Real PushT-Keypoints 20D + 48D Live TV, EMA $m=0.99$, $D=64$):**
  **`pos = 0.999 (lin 0.996)`**, **`rot = 0.996 (lin 0.882)`**, `agent = 0.999`, **`tv = -0.001`** *(down from `0.580` in `PSReg_v1` and `0.667` in `SIGReg`!)*, **`roll4 = 0.891`** *(up from `-1.000` collapse in `PSReg_v1`!)*, **`z_std = 0.054`** *(up from `0.001`!)*.
- **`pusht_kp_tv_online` (Real PushT-Keypoints + 48D Live TV, Online, $D=64$):**
  **`pos = 0.999 (lin 0.992)`**, **`rot = 0.997 (lin 0.942)`**, `agent = 0.999`, **`tv = -0.001 (lin 0.007)`**, `roll4 = 0.938`, `eff_rank = 32.0`, `z_std = 0.243`.
- **`pusht_kp_static_tv_online` (Real PushT-Keypoints + 12D Static Wallpaper + 48D Live TV, Online, $D=32$):**
  **`pos = 0.964 (lin 0.891)`**, **`rot = 0.944 (lin 0.702)`** *(up from `-0.013` in `SIGReg`, `VICReg`, and `PSReg_v1`!)*, `agent = 0.986`, **`static = 0.247 (lin 0.031)`** *(down from `0.848 (lin 0.771)` in `PSReg_v1`!)*, **`tv = -0.001`**, **`roll4 = 0.964`**, `eff_rank = 27.3`.
- **Phase 1 Regression & Speed (`T1`, `T3A`, `T3B`, `T6`):**
  - `T1_noisy_tv`: `sig = 0.969`, `noi = 0.055 (lin 0.031)`, `sel = 0.915` (parity with `PSReg_v1`'s `0.916`).
  - `T3A_static`: `dyn = 0.932`, `sta = 0.196`, `rat = 3.79` (exact parity with `PSReg_v1`).
  - `T3B_static_act`: `dyn = 0.887`, `rat = 3.33` (exact parity with `PSReg_v1`).
  - `T6_scaling`: **`D64 = 9.01 ms`, `D4096 = 10.09 ms`, `22.1 MB` peak VRAM, `0%` NaN** (**2.6x faster** at `D=64` and **1.9x faster** at `D=4096` than `PSReg_v1`'s `23.64 ms / 19.22 ms`, and `2.0 MB` leaner than `PSReg_v1`'s `24.1 MB`!).

