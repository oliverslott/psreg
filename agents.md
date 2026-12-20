# AGENTS.md — Predictable-Spread Regularization (SIGReg Replacement)

## Core Research Thesis

> **"Stop rewarding "raw spread" (how different frames look right now — what SIGReg and VICReg do). Instead, reward only "predictable spread" — how much better the AI can predict a future state than just guessing the average."**

---

## 1. Problem Background

In Joint-Embedding Predictive Architectures (JEPAs) and non-contrastive self-supervised world models, preventing **representation collapse** (mapping all frames/states to a constant or low-rank subspace) is essential.

- **VICReg** prevents collapse by maximizing marginal variance per dimension and minimizing off-diagonal covariance across a batch of representations $Z_t$.
- **SIGReg** (Sketched Isotropic Gaussian Regularization, e.g., LeJEPA) goes further by matching the *entire* empirical marginal distribution of $Z_t$ to an isotropic standard Gaussian $\mathcal{N}(0, I)$ using randomized 1D projections (Cramér–Wold / Epps–Pulley normality tests or sliced distributional distances).

### The Fundamental Flaw of Raw-Spread Regularizers
Both SIGReg and VICReg reward **raw marginal spread** — how spread out or Gaussian the embeddings $Z_t$ look *right now*, regardless of whether those variations are actually predictable over time.

Because of the Law of Total Variance:
$$\operatorname{Cov}(Z_{t+k}) = \underbrace{\operatorname{Cov}\!\big(\mathbb{E}[Z_{t+k} \mid Z_t]\big)}_{\text{Predictable Spread}} + \underbrace{\mathbb{E}\!\big[\operatorname{Cov}(Z_{t+k} \mid Z_t)\big]}_{\text{Unpredictable Noise Spread}}$$

Any regularizer that pushes up raw marginal spread $\operatorname{Cov}(Z_{t+k})$ (or forces $Z_t \sim \mathcal{N}(0, I)$ unconditionally) gives the encoder credit for encoding **unpredictable stochastic noise** (TV static, wind-blown leaves, sensor grain, random lighting flicker) simply because noisy features naturally vary across frames and look Gaussian!

### Our Goal
Invent a **mathematically rigorous, differentiable, collapse-proof replacement for SIGReg** that:
1. **Rewards only predictable spread** — representations that allow a predictor $P_\phi(Z_t)$ (optionally action-conditioned $P_\phi(Z_t, a_t)$) to predict future latent states $Z_{t+k}$ substantially better than trivial baselines (such as guessing the batch/marginal mean $\bar{Z}_{t+k}$).
2. **Assigns zero or negative reward to unpredictable spread** — pure noise, stochastic distractors, or frame-local static must receive no regularization bonus (or be actively suppressed).
3. **Resists all known collapse & shortcut exploits**, including:
   - **Constant collapse:** $Z_t = c$ for all $t$.
   - **Dimensional / rank-1 collapse:** encoding only a single scalar feature (e.g., a trivial 1D sine wave or frame counter) that is 100% predictable across time.
   - **Scale inflation / norm cheating:** blowing up $\|Z_t\| \to \infty$ to inflate raw MSE reduction without increasing true relative predictability ($R^2$ / SNR / mutual information).
   - **Static-identity / copy-paste shortcuts:** encoding static background IDs or slow trivial artifacts without capturing rich, multi-dimensional, temporally dynamic structure.
   - **Early-collapse gradient starvation:** vanishing or exploding gradients when representations start near-collapsed.
4. **Is practical at scale** — cleanly implementable in PyTorch as a drop-in SIGReg replacement, numerically stable under mini-batches, and efficient (ideally $O(BD)$ or $O(BM)$ with $M$ sketches, avoiding brittle full $D \times D$ eigendecompositions when $D$ is large).
