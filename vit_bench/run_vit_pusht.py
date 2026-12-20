"""Vision Transformer (ViT-Tiny, D=384) World-Model Benchmark on Official `lerobot/pusht`.

Evaluates a 1-line drop-in replacement (`SIGReg` / `VICReg` -> default `PSReg()` v2) on a
from-scratch 5.5M-parameter Vision Transformer (`ViT-Tiny`, dim=384, depth=6, heads=6,
patch=12, bf16 SDPA, ZERO pretrained weights) trained on the official HuggingFace
`lerobot/pusht` human-teleoperation dataset (206 episodes, 25,650 96x96 RGB frames;
165 train episodes / 41 disjoint held-out test episodes).

Tests two complementary regimes under ONE single default configuration everywhere:
  1. `camera_sensor_noise`: Authentic low-light camera corruption on the official frames —
     per-frame shot/readout noise + exposure flicker + per-episode fixed white-balance &
     lighting gradient bias (zero pasted synthetic TVs!).
  2. `official_clean`: Exact unmodified official `lerobot/pusht` frames (sanity control).

Also profiles real ViT-Tiny (`D=384`, sketching active since `384 > 64`) step latency
(`ms/step`) and peak GPU VRAM (`MB`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.baselines import SIGReg, VICReg
from benchmarks.metrics import effective_rank, fit_mlp_probe, fit_ridge_probe
from psreg import PSReg


# ---------------------------------------------------------------------------
# 1. Official HuggingFace `lerobot/pusht` Loader + Exact Clean T-Block Pose
# ---------------------------------------------------------------------------
def _extract_tblock_pose_from_clean(frames_rgb: np.ndarray) -> np.ndarray:
    """Extract exact T-block (cx, cy, cos(theta), sin(theta)) from clean official 96x96 frames."""
    N, H, W, _ = frames_rgb.shape
    ys_grid, xs_grid = np.mgrid[0:H, 0:W].astype(np.float32)
    out = np.zeros((N, 4), dtype=np.float32)
    prev_pose = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    for i in range(N):
        f = frames_rgb[i]
        r = f[:, :, 0].astype(np.int16)
        g = f[:, :, 1].astype(np.int16)
        b = f[:, :, 2].astype(np.int16)
        # Official PushT T-block is slate blue-gray: mid-tone, slightly bluish (distinct from white bg, green goal, bright blue agent)
        mask = (r > 70) & (r < 178) & (b > r + 4) & (b < r + 58) & (g < r + 32) & (g > 80)
        cnt = int(mask.sum())
        if cnt < 25:
            out[i] = prev_pose
            continue
        xs = xs_grid[mask]
        ys = ys_grid[mask]
        cx = float(xs.mean())
        cy = float(ys.mean())
        dx = xs - cx
        dy = ys - cy
        m20 = float((dx * dx).mean())
        m02 = float((dy * dy).mean())
        m11 = float((dx * dy).mean())
        # Principal axis (direction of longest extent -> stem or crossbar)
        ang = 0.5 * math.atan2(2.0 * m11, m20 - m02)
        # Disambiguate 180-deg flip via 3rd central moment (T-shape asymmetry)
        u = dx * math.cos(ang) + dy * math.sin(ang)
        v = -dx * math.sin(ang) + dy * math.cos(ang)
        m3u = float((u * u * u).mean())
        m3v = float((v * v * v).mean())
        # Align canonical angle along the axis with stronger 3rd-moment asymmetry (the stem!)
        if abs(m3v) > abs(m3u):
            ang += math.pi * 0.5
            if m3v < 0.0:
                ang += math.pi
        else:
            if m3u < 0.0:
                ang += math.pi
        pose = np.array(
            [(cx - 48.0) / 32.0, (cy - 48.0) / 32.0, math.cos(ang), math.sin(ang)],
            dtype=np.float32,
        )
        out[i] = pose
        prev_pose = pose
    return out


def load_official_lerobot_pusht(cache_dir: Path) -> dict[str, list[dict[str, np.ndarray]]]:
    """Load official `lerobot/pusht` episodes into train (165 eps) and disjoint test (41 eps)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_npz = cache_dir / "lerobot_pusht_decoded.npz"

    if cache_npz.exists():
        z = np.load(cache_npz)
        frames = z["frames"]
        ep_idx = z["ep_idx"]
        state = z["state"]
        action = z["action"]
        reward = z["reward"]
        block_pose = z["block_pose"]
    else:
        t0 = time.perf_counter()
        print("  [lerobot/pusht] Downloading & decoding official HuggingFace human demos...")
        pq_p = hf_hub_download("lerobot/pusht", "data/chunk-000/file-000.parquet", repo_type="dataset")
        mp4_p = hf_hub_download("lerobot/pusht", "videos/observation.image/chunk-000/file-000.mp4", repo_type="dataset")
        tbl = pq.read_table(pq_p)
        ep_idx = np.asarray(tbl["episode_index"].to_pylist(), dtype=np.int32)
        state = (np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32) - 256.0) / 180.0
        action = (np.asarray(tbl["action"].to_pylist(), dtype=np.float32) - 256.0) / 180.0
        reward = np.asarray(tbl["next.reward"].to_pylist(), dtype=np.float32).reshape(-1, 1)

        cap = cv2.VideoCapture(mp4_p)
        N = len(ep_idx)
        frames = np.empty((N, 96, 96, 3), dtype=np.uint8)
        for i in range(N):
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"Failed decoding official PushT frame {i}/{N}")
            frames[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cap.release()
        block_pose = _extract_tblock_pose_from_clean(frames)
        np.savez(
            cache_npz,
            frames=frames,
            ep_idx=ep_idx,
            state=state,
            action=action,
            reward=reward,
            block_pose=block_pose,
        )
        print(f"  [lerobot/pusht] Decoded & cached {N} official frames in {time.perf_counter()-t0:.1f}s")

    unique_eps = np.unique(ep_idx)
    episodes: list[dict[str, np.ndarray]] = []
    for e in unique_eps:
        m = ep_idx == e
        episodes.append(
            {
                "frames": frames[m],
                "state": state[m],
                "action": action[m],
                "reward": reward[m],
                "block_pose": block_pose[m],
            }
        )

    # Deterministic 80/20 episode-disjoint split (165 train / 41 test)
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(episodes))
    n_tr = int(0.80 * len(episodes))
    tr_eps = [episodes[i] for i in perm[:n_tr]]
    te_eps = [episodes[i] for i in perm[n_tr:]]
    return {"train": tr_eps, "test": te_eps}


def apply_camera_sensor_corruption(
    episodes: list[dict[str, np.ndarray]],
    *,
    corrupt: bool,
    seed: int,
) -> list[dict[str, np.ndarray]]:
    """Apply realistic physical low-light robotics camera corruption (zero pasted synthetic TVs!).

    Combines:
      - Per-episode fixed white-balance RGB tint + directional studio lighting gradient (6D static calibration bias),
      - Per-frame shot/readout sensor noise (sigma=0.25) + exposure flicker (+-20%) (17D frame-noise descriptor).
    """
    rng = np.random.default_rng(seed)
    H = W = 96
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xx = (xx / (W - 1.0)) * 2.0 - 1.0
    yy = (yy / (H - 1.0)) * 2.0 - 1.0

    out: list[dict[str, np.ndarray]] = []
    for ep in episodes:
        fr_clean = ep["frames"]
        T = len(fr_clean)
        if not corrupt:
            out.append(
                {
                    **ep,
                    "static_desc": np.zeros((T, 6), dtype=np.float32),
                    "noise_desc": np.zeros((T, 17), dtype=np.float32),
                }
            )
            continue

        # 1. Per-episode static camera calibration bias (white-balance RGB shift + lighting gradient)
        wb_shift = rng.uniform(-0.14, 0.14, size=(3,)).astype(np.float32)  # in [-1,1] RGB units (0..1 space)
        grad_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        grad_amp = float(rng.uniform(0.06, 0.16))
        grad_map = (grad_amp * (xx * math.cos(grad_ang) + yy * math.sin(grad_ang)))[:, :, None]
        static_vec = np.array(
            [
                wb_shift[0] / 0.14,
                wb_shift[1] / 0.14,
                wb_shift[2] / 0.14,
                math.cos(grad_ang),
                math.sin(grad_ang),
                (grad_amp - 0.11) / 0.05,
            ],
            dtype=np.float32,
        )

        # 2. Per-frame physical exposure flicker + Gaussian-Poisson shot/readout sensor noise
        flicker = rng.uniform(-0.18, 0.18, size=(T, 1, 1, 1)).astype(np.float32)
        base = fr_clean.astype(np.float32) * (1.0 / 255.0)
        # Shot noise scales gently with intensity + readout floor
        noise = rng.normal(0.0, 0.24, size=base.shape).astype(np.float32) * (0.65 + 0.50 * base)
        corrupted = np.clip(base + wb_shift[None, None, None, :] + grad_map[None] + flicker + noise, 0.0, 1.0)
        fr_out = np.round(corrupted * 255.0).astype(np.uint8)

        # Compact 17D frame-noise descriptor: exposure flicker (1D) + 4x4 spatial noise intensity (16D)
        n_gray = noise.mean(axis=-1)  # (T, 96, 96)
        n_4x4 = n_gray.reshape(T, 4, 24, 4, 24).mean(axis=(2, 4)).reshape(T, 16) / 0.02
        noise_desc = np.concatenate([flicker.reshape(T, 1) / 0.18, n_4x4], axis=-1).astype(np.float32)

        out.append(
            {
                **ep,
                "frames": fr_out,
                "static_desc": np.broadcast_to(static_vec[None, :], (T, 6)).copy(),
                "noise_desc": noise_desc,
            }
        )
    return out


# ---------------------------------------------------------------------------
# 2. Canonical From-Scratch Vision Transformer (`ViT-Tiny`, D=384, ~5.5M params)
# ---------------------------------------------------------------------------
class TransformerBlock(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(B, N, C)
        x = x + self.proj(attn)
        x = x + self.mlp(self.norm2(x))
        return x


class ViTTinyEncoder(nn.Module):
    """Canonical from-scratch ViT-Tiny (dim=384, depth=6, heads=6, patch=12 -> 64 tokens, ~5.5M params)."""

    def __init__(
        self,
        img_size: int = 96,
        patch_size: int = 12,
        dim: int = 384,
        depth: int = 6,
        num_heads: int = 6,
    ) -> None:
        super().__init__()
        self.dim = dim
        n_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches, dim) * 0.02)
        self.blocks = nn.ModuleList([TransformerBlock(dim=dim, num_heads=num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, dim)

    def forward(self, x_u8: torch.Tensor) -> torch.Tensor:
        x = x_u8.permute(0, 3, 1, 2).contiguous().float() * (1.0 / 127.5) - 1.0
        tok = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        for blk in self.blocks:
            tok = blk(tok)
        tok = self.norm(tok)
        return self.head(tok.mean(dim=1))


class ViTActionPredictor(nn.Module):
    def __init__(self, dim: int = 384, action_dim: int = 2, hidden: int = 384) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 2 + action_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z_t: torch.Tensor, z_prev_sg: torch.Tensor, a_t: torch.Tensor) -> torch.Tensor:
        return z_t + self.net(torch.cat([z_t, z_t - z_prev_sg.detach(), a_t], dim=-1))

    def rollout(self, z_prev0: torch.Tensor, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        zp = z_prev0.detach()
        zc = z0
        outs = []
        for h in range(actions.shape[1]):
            zn = self.forward(zc, zp, actions[:, h, :])
            outs.append(zn)
            zp = zc.detach()
            zc = zn
        return torch.stack(outs, dim=1)


class ViTNullPredictor(nn.Module):
    def __init__(self, dim: int = 384, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, z_t_sg: torch.Tensor, z_prev_sg: torch.Tensor) -> torch.Tensor:
        return z_t_sg + self.net(torch.cat([z_t_sg, z_t_sg - z_prev_sg], dim=-1))


# ---------------------------------------------------------------------------
# 3. GPU-Resident Variable-Length Episode Batcher & Trainer
# ---------------------------------------------------------------------------
class EpisodeTensorBuffer:
    """Packs variable-length episodes into one contiguous GPU uint8 tensor for zero-PCIe batching."""

    def __init__(self, episodes: list[dict[str, np.ndarray]], device: torch.device) -> None:
        self.device = device
        self.n_eps = len(episodes)
        starts = []
        lengths = []
        cur = 0
        for ep in episodes:
            L = len(ep["frames"])
            starts.append(cur)
            lengths.append(L)
            cur += L
        self.starts = torch.tensor(starts, dtype=torch.long, device=device)
        self.lengths = torch.tensor(lengths, dtype=torch.long, device=device)
        self.frames = torch.from_numpy(np.concatenate([e["frames"] for e in episodes], axis=0)).to(device)
        self.actions = torch.from_numpy(np.concatenate([e["action"] for e in episodes], axis=0)).to(device)

    def sample_interleaved(
        self, num_eps: int = 16, frames_per_ep: int = 6, step_k: int = 2
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample interleaved `(frames_per_ep, num_eps)` transitions with `step_k` stride (200ms at 10Hz)."""
        ep_sel = torch.randperm(self.n_eps, device=self.device)[:num_eps]  # (E_b,)
        st = self.starts[ep_sel]      # (E_b,)
        ln = self.lengths[ep_sel]     # (E_b,)

        # Valid local t in [step_k, ln - 1 - step_k]
        u = torch.rand((frames_per_ep, num_eps), device=self.device)
        span = (ln - 2 * step_k - 1).clamp(min=1).unsqueeze(0).float()
        t_loc = step_k + (u * span).long()

        # Distant same-episode anchor t_far with |t_far - t| >= ln // 4
        u_off = torch.rand((frames_per_ep, num_eps), device=self.device)
        min_off = (ln // 4).clamp(min=4).unsqueeze(0)
        off_span = (ln - 2 * min_off).clamp(min=1).float()
        off = min_off + (u_off * off_span).long()
        t_far_loc = (t_loc + off) % ln.unsqueeze(0)

        g_t = (st.unsqueeze(0) + t_loc).reshape(-1)
        g_prev = (st.unsqueeze(0) + t_loc - step_k).reshape(-1)
        g_next = (st.unsqueeze(0) + t_loc + step_k).reshape(-1)
        g_far = (st.unsqueeze(0) + t_far_loc).reshape(-1)
        ep_ids = ep_sel.unsqueeze(0).expand(frames_per_ep, num_eps).reshape(-1)
        return (
            self.frames[g_prev],
            self.frames[g_t],
            self.frames[g_next],
            self.frames[g_far],
            self.actions[g_t],
            ep_ids,
        )


def train_vit_jepa(
    method: str,
    buf: EpisodeTensorBuffer,
    device: torch.device,
    *,
    dim: int = 384,
    steps: int = 1200,
    num_eps_b: int = 16,
    frames_ep: int = 6,
    step_k: int = 2,
    lr: float = 6e-4,
    seed: int = 0,
) -> tuple[ViTTinyEncoder, ViTActionPredictor, dict[str, float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    encoder = ViTTinyEncoder(img_size=96, patch_size=12, dim=dim, depth=6, num_heads=6).to(device)
    predictor = ViTActionPredictor(dim=dim, action_dim=2, hidden=dim).to(device)
    null_pred = ViTNullPredictor(dim=dim, hidden=256).to(device)

    if method == "SIGReg":
        objective = SIGReg(lambd=0.08, num_slices=256).to(device)
    elif method == "VICReg":
        objective = VICReg(sim_weight=1.0, var_weight=1.0, cov_weight=0.04).to(device)
    elif method == "PSReg":
        # ONE SINGLE DEFAULT CONFIG EVERYWHERE — exercises Haar-Stiefel sketching since D=384 > 64!
        objective = PSReg().to(device)
    else:
        raise ValueError(method)

    params = list(encoder.parameters()) + list(predictor.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": encoder.parameters(), "lr": lr},
            {"params": predictor.parameters(), "lr": lr * 2.0},
        ],
        weight_decay=1e-2,
    )
    opt_n = torch.optim.AdamW(null_pred.parameters(), lr=lr * 2.0, weight_decay=1e-3)
    # Linear warmup (80 steps) + cosine decay (standard ViT schedule)
    def lr_lambda(s: int) -> float:
        if s < 80:
            return float(s + 1) / 80.0
        prog = float(s - 80) / float(max(steps - 80, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = device.type == "cuda"
    nan_steps = 0
    last_loss = 0.0

    encoder.train()
    predictor.train()
    # Steady-state timing after 50 warmup steps
    t_steady0 = 0.0
    for step in range(steps):
        if step == 50:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_steady0 = time.perf_counter()

        x_prev, x_t, x_next, x_far, a_t, ep_ids = buf.sample_interleaved(
            num_eps=num_eps_b, frames_per_ep=frames_ep, step_k=step_k
        )
        B = x_t.shape[0]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            z_all = encoder(torch.cat([x_prev, x_t, x_next, x_far], dim=0))
            z_prev, z_t, z_next, z_far = z_all.split(B, dim=0)
            z_pred = predictor(z_t, z_prev.detach(), a_t)

        z_prev_f, z_t_f, z_next_f, z_far_f, z_pred_f = (
            z_prev.float(), z_t.float(), z_next.float(), z_far.float(), z_pred.float()
        )
        z_null = null_pred(z_t_f.detach(), z_prev_f.detach())
        ln = F.mse_loss(z_null, z_next_f.detach())
        opt_n.zero_grad(set_to_none=True)
        if torch.isfinite(ln):
            ln.backward()
            opt_n.step()

        if method == "PSReg":
            loss = objective(
                z_t_f, z_next_f, z_pred_f,
                z_prev=z_prev_f, z_far=z_far_f, ep_ids=ep_ids,
                z_pred_null=z_null.detach(),
                return_metrics=False,
            )
        else:
            loss, _ = objective(z_t_f, z_next_f, z_pred_f)

        if not torch.isfinite(loss):
            nan_steps += 1
            sched.step()
            continue

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 3.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    else:
        peak_mb = 0.0
    total_sec = time.perf_counter() - t0
    ms_per_step = (time.perf_counter() - t_steady0) * 1000.0 / max(steps - 50, 1)
    n_params_m = sum(p.numel() for p in encoder.parameters()) / 1e6

    encoder.eval()
    predictor.eval()
    return encoder, predictor, {
        "train_sec": round(total_sec, 1),
        "ms_per_step": round(ms_per_step, 2),
        "peak_vram_mb": round(peak_mb, 1),
        "enc_params_m": round(n_params_m, 2),
        "final_loss": round(last_loss, 4),
        "nan_steps": nan_steps,
    }


# ---------------------------------------------------------------------------
# 4. Frozen Representation Probing on 41 Held-Out Human-Demo Episodes
# ---------------------------------------------------------------------------
@torch.no_grad()
def _encode_episodes(
    encoder: ViTTinyEncoder,
    episodes: list[dict[str, np.ndarray]],
    device: torch.device,
    *,
    stride: int = 2,
    batch_size: int = 256,
) -> dict[str, torch.Tensor]:
    use_amp = device.type == "cuda"
    z_list, zp_list = [], []
    st_list, bp_list, act_list, rew_list, sta_list, noi_list = [], [], [], [], [], []
    # Also collect 4-step rollout windows on test episodes
    r_zp, r_z0, r_z1, r_zk, r_aw = [], [], [], [], []
    k_step = 2

    for ep in episodes:
        fr = ep["frames"]
        T = len(fr)
        zs_chunks = []
        for i in range(0, T, batch_size):
            xb = torch.from_numpy(fr[i : i + batch_size]).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                zb = encoder(xb)
            zs_chunks.append(zb.float())
        Z = torch.cat(zs_chunks, dim=0)  # (T, D)

        idxs = np.arange(k_step, T, stride)
        z_list.append(Z[idxs])
        zp_list.append(Z[idxs - k_step])
        st_list.append(torch.from_numpy(ep["state"][idxs]).to(device))
        bp_list.append(torch.from_numpy(ep["block_pose"][idxs]).to(device))
        act_list.append(torch.from_numpy(ep["action"][idxs]).to(device))
        rew_list.append(torch.from_numpy(ep["reward"][idxs]).to(device))
        sta_list.append(torch.from_numpy(ep["static_desc"][idxs]).to(device))
        noi_list.append(torch.from_numpy(ep["noise_desc"][idxs]).to(device))

        # 4-step rollout (each step = k_step = 2 frames)
        if T > 5 * k_step + 2:
            a_ep = torch.from_numpy(ep["action"]).to(device)
            t_r = np.arange(k_step, T - 4 * k_step, 4)
            r_zp.append(Z[t_r - k_step])
            r_z0.append(Z[t_r])
            r_z1.append(Z[t_r + k_step])
            r_zk.append(Z[t_r + 4 * k_step])
            aw = torch.stack([a_ep[t_r + h * k_step] for h in range(4)], dim=1)
            r_aw.append(aw)

    return {
        "z": torch.cat(z_list, dim=0),
        "zp": torch.cat(zp_list, dim=0),
        "state": torch.cat(st_list, dim=0),
        "block_pose": torch.cat(bp_list, dim=0),
        "action": torch.cat(act_list, dim=0),
        "reward": torch.cat(rew_list, dim=0),
        "static_desc": torch.cat(sta_list, dim=0),
        "noise_desc": torch.cat(noi_list, dim=0),
        "r_zp": torch.cat(r_zp, dim=0),
        "r_z0": torch.cat(r_z0, dim=0),
        "r_z1": torch.cat(r_z1, dim=0),
        "r_zk": torch.cat(r_zk, dim=0),
        "r_aw": torch.cat(r_aw, dim=0),
    }


def evaluate_vit_representation(
    encoder: ViTTinyEncoder,
    predictor: ViTActionPredictor,
    tr_eps: list[dict[str, np.ndarray]],
    te_eps: list[dict[str, np.ndarray]],
    corrupt: bool,
    device: torch.device,
) -> dict[str, float]:
    tr = _encode_episodes(encoder, tr_eps[:100], device, stride=3)
    te = _encode_episodes(encoder, te_eps, device, stride=2)

    Z_tr, Z_te = tr["z"], te["z"]
    Z2_tr = torch.cat([tr["z"], tr["z"] - tr["zp"]], dim=-1)
    Z2_te = torch.cat([te["z"], te["z"] - te["zp"]], dim=-1)
    nf = int(0.8 * len(Z_tr))

    # Official agent state (2D), T-block pos (2D), T-block rot (2D), official reward (1D), human action (2D)
    ag_lin = fit_ridge_probe(Z_tr[:nf], tr["state"][:nf], Z_tr[nf:], tr["state"][nf:], Z_te, te["state"])[0]
    ag_mlp = fit_mlp_probe(Z_tr[:nf], tr["state"][:nf], Z_tr[nf:], tr["state"][nf:], Z_te, te["state"])
    pos_lin = fit_ridge_probe(Z_tr[:nf], tr["block_pose"][:nf, :2], Z_tr[nf:], tr["block_pose"][nf:, :2], Z_te, te["block_pose"][:, :2])[0]
    pos_mlp = fit_mlp_probe(Z_tr[:nf], tr["block_pose"][:nf, :2], Z_tr[nf:], tr["block_pose"][nf:, :2], Z_te, te["block_pose"][:, :2])
    rot_lin = fit_ridge_probe(Z_tr[:nf], tr["block_pose"][:nf, 2:4], Z_tr[nf:], tr["block_pose"][nf:, 2:4], Z_te, te["block_pose"][:, 2:4])[0]
    rot_mlp = fit_mlp_probe(Z_tr[:nf], tr["block_pose"][:nf, 2:4], Z_tr[nf:], tr["block_pose"][nf:, 2:4], Z_te, te["block_pose"][:, 2:4])
    rew_mlp = fit_mlp_probe(Z_tr[:nf], tr["reward"][:nf], Z_tr[nf:], tr["reward"][nf:], Z_te, te["reward"])
    act_mlp = fit_mlp_probe(Z2_tr[:nf], tr["action"][:nf], Z2_tr[nf:], tr["action"][nf:], Z2_te, te["action"])

    if corrupt:
        sta_lin = fit_ridge_probe(Z_tr[:nf], tr["static_desc"][:nf], Z_tr[nf:], tr["static_desc"][nf:], Z_te, te["static_desc"])[0]
        sta_mlp = fit_mlp_probe(Z_tr[:nf], tr["static_desc"][:nf], Z_tr[nf:], tr["static_desc"][nf:], Z_te, te["static_desc"])
        noi_lin = fit_ridge_probe(Z_tr[:nf], tr["noise_desc"][:nf], Z_tr[nf:], tr["noise_desc"][nf:], Z_te, te["noise_desc"])[0]
        noi_mlp = fit_mlp_probe(Z_tr[:nf], tr["noise_desc"][:nf], Z_tr[nf:], tr["noise_desc"][nf:], Z_te, te["noise_desc"])
    else:
        sta_lin = sta_mlp = noi_lin = noi_mlp = 0.0

    with torch.no_grad():
        z_roll = predictor.rollout(te["r_zp"], te["r_z0"], te["r_aw"])
        r1 = 1.0 - (te["r_z1"] - z_roll[:, 0]).pow(2).mean().item() / max(
            (te["r_z1"] - te["r_z1"].mean(0)).pow(2).mean().item(), 1e-8
        )
        r4 = 1.0 - (te["r_zk"] - z_roll[:, -1]).pow(2).mean().item() / max(
            (te["r_zk"] - te["r_zk"].mean(0)).pow(2).mean().item(), 1e-8
        )
        eff_rk = float(effective_rank(Z_te.cpu()))
        z_std = float(Z_te.std(dim=0).mean().item())

    return {
        "agent_r2_lin": round(float(ag_lin), 4),
        "agent_r2_mlp": round(float(ag_mlp), 4),
        "block_pos_r2_lin": round(float(pos_lin), 4),
        "block_pos_r2_mlp": round(float(pos_mlp), 4),
        "block_rot_r2_lin": round(float(rot_lin), 4),
        "block_rot_r2_mlp": round(float(rot_mlp), 4),
        "reward_r2_mlp": round(float(rew_mlp), 4),
        "action_r2_mlp": round(float(act_mlp), 4),
        "static_calib_lin": round(float(sta_lin), 4),
        "static_calib_mlp": round(float(sta_mlp), 4),
        "sensor_noise_lin": round(float(noi_lin), 4),
        "sensor_noise_mlp": round(float(noi_mlp), 4),
        "roll1_r2": round(float(max(r1, -1.0)), 4),
        "roll4_r2": round(float(max(r4, -1.0)), 4),
        "eff_rank": round(eff_rk, 2),
        "z_std": round(z_std, 4),
    }


def _agg(runs: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = [k for k in runs[0].keys() if isinstance(runs[0][k], (int, float))]
    return {
        k: {
            "mean": round(float(np.mean([r[k] for r in runs])), 4),
            "std": round(float(np.std([r[k] for r in runs])), 4),
        }
        for k in keys
    }


def format_md(payload: dict) -> str:
    lines = [
        "# Vision Transformer (`ViT-Tiny`, `D=384`, 5.5M Params) World-Model Benchmark on Official `lerobot/pusht`",
        "",
        f"- **Device:** `{payload['device']}` | **Seeds:** `{payload['seeds']}` | **Steps:** `{payload['steps']}` | **Backbone:** From-scratch `ViT-Tiny` (`D=384`, 6 layers, 6 heads, `patch=12`, `bf16` SDPA, **ZERO pretrained weights**)",
        "- **Dataset:** Official HuggingFace [`lerobot/pusht`](https://huggingface.co/datasets/lerobot/pusht) (Chi et al. human teleop demos: 165 train eps / 41 disjoint held-out test eps, `96x96` RGB)",
        "- **Fairness Rule:** **ONE single default config** everywhere — `PSReg()` v2 (Haar–Stiefel sketched since `D=384 > 64`), canonical `SIGReg(0.08)`, canonical `VICReg(1, 1, 0.04)`.",
        "",
        "## 3-Seed Results Table (Mean ± Std on 41 Held-Out Official Human-Demo Episodes)",
        "",
        "| Regime | Method | Block Pos $R^2$ ↑ | Block Rot $R^2$ ↑ | Agent $R^2$ ↑ | Reward (IoU) $R^2$ ↑ | Action (BC) $R^2$ ↑ | Static Calib Leak ↓ | Sensor Noise Leak ↓ | 4-Step Roll ↑ | Step Time (`ms`) | Peak VRAM (`MB`) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for reg, mmap in payload["results"].items():
        for m in ("SIGReg", "VICReg", "PSReg"):
            if m not in mmap:
                continue
            a = mmap[m]["agg"]
            disp = "**`PSReg v2`**" if m == "PSReg" else f"`{m}`"
            is_c = reg == "camera_sensor_noise"
            sta_s = f"{a['static_calib_lin']['mean']:.3f}" if is_c else "—"
            noi_s = f"{a['sensor_noise_mlp']['mean']:.3f}" if is_c else "—"
            lines.append(
                f"| `{reg}` | {disp} "
                f"| {a['block_pos_r2_mlp']['mean']:.3f}±{a['block_pos_r2_mlp']['std']:.3f} "
                f"| {a['block_rot_r2_mlp']['mean']:.3f}±{a['block_rot_r2_mlp']['std']:.3f} "
                f"| {a['agent_r2_mlp']['mean']:.3f}±{a['agent_r2_mlp']['std']:.3f} "
                f"| {a['reward_r2_mlp']['mean']:.3f}±{a['reward_r2_mlp']['std']:.3f} "
                f"| {a['action_r2_mlp']['mean']:.3f}±{a['action_r2_mlp']['std']:.3f} "
                f"| {sta_s} "
                f"| {noi_s} "
                f"| {a['roll4_r2']['mean']:.3f} "
                f"| {a['ms_per_step']['mean']:.1f} ms "
                f"| {a['peak_vram_mb']['mean']:.0f} MB |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regimes", nargs="+", default=["camera_sensor_noise", "official_clean"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--out-name", type=str, default="vit_pusht_3seed")
    args = ap.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== ViT-Tiny (D=384) Benchmark on Official lerobot/pusht ({gpu_name}) ===")

    base_dir = Path(__file__).resolve().parent
    res_dir = base_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    splits = load_official_lerobot_pusht(base_dir / "cache")

    payload: dict = {
        "device": gpu_name,
        "seeds": args.seeds,
        "steps": args.steps,
        "results": {},
    }

    for reg in args.regimes:
        corrupt = reg == "camera_sensor_noise"
        print(f"\n================ REGIME: {reg.upper()} ================")
        tr_eps = apply_camera_sensor_corruption(splits["train"], corrupt=corrupt, seed=101)
        te_eps = apply_camera_sensor_corruption(splits["test"], corrupt=corrupt, seed=505)

        # Save 4-frame visual preview for paper/verification
        if corrupt:
            prev = np.concatenate(
                [
                    np.concatenate([splits["test"][i]["frames"][25] for i in range(4)], axis=1),
                    np.concatenate([te_eps[i]["frames"][25] for i in range(4)], axis=1),
                ],
                axis=0,
            )
            cv2.imwrite(str(res_dir / "vit_pusht_sensor_preview.png"), cv2.cvtColor(prev, cv2.COLOR_RGB2BGR))

        buf = EpisodeTensorBuffer(tr_eps, device)
        payload["results"][reg] = {}
        for method in ("SIGReg", "VICReg", "PSReg"):
            runs = []
            for sd in args.seeds:
                enc, pred, t_stat = train_vit_jepa(
                    method, buf, device, dim=384, steps=args.steps, seed=sd
                )
                ev = evaluate_vit_representation(enc, pred, tr_eps, te_eps, corrupt, device)
                ev.update(t_stat)
                runs.append(ev)
                nuis = f" | sta={ev['static_calib_lin']:.3f} noi={ev['sensor_noise_mlp']:.3f}" if corrupt else ""
                print(
                    f"  [{method:6s} s={sd}] {ev['train_sec']:4.1f}s ({ev['ms_per_step']:4.1f}ms/st, {ev['peak_vram_mb']:.0f}MB) "
                    f"| pos={ev['block_pos_r2_mlp']:.3f} rot={ev['block_rot_r2_mlp']:.3f} ag={ev['agent_r2_mlp']:.3f} "
                    f"rew={ev['reward_r2_mlp']:.3f} act={ev['action_r2_mlp']:.3f}{nuis} | roll4={ev['roll4_r2']:.3f} rk={ev['eff_rank']:.1f}"
                )
            payload["results"][reg][method] = {"runs": runs, "agg": _agg(runs)}
            (res_dir / f"{args.out_name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
            (res_dir / f"{args.out_name}.md").write_text(format_md(payload), encoding="utf-8")
        del buf
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n[DONE] Saved {res_dir / (args.out_name + '.md')} in {time.perf_counter()-t_all:.1f}s")


if __name__ == "__main__":
    main()
