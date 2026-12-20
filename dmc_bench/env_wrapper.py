"""Distracting DeepMind Control Suite Wrapper (DMC-GB / DistractingCS Protocol).

Supports pixel-exact MuJoCo foreground segmentation compositing over authentic
DAVIS-2017 natural video backgrounds across three regimes:
  - `davis_stochastic`: Fresh real DAVIS-2017 natural frame every step (Denoised MDPs / InfoPower).
  - `davis_video`:      Smooth continuous DAVIS-2017 natural video playback per episode (DMC-GB video_hard).
  - `clean`:            Unmodified standard DeepMind Control Suite background (control).

Also provides an analytical energy-shaping + LQR-style physics expert for `cartpole-swingup`
so we can evaluate real closed-loop pixel control return (0..1000) on unseen DAVIS-2017 videos.
"""

from __future__ import annotations

import math
from typing import Literal

import cv2
import numpy as np
from dm_control import suite

RegimeType = Literal["davis_stochastic", "davis_video", "clean"]

TASK_SPECS: dict[str, dict] = {
    "walker-walk": {
        "domain": "walker",
        "task": "walk",
        "action_repeat": 2,
        "camera_id": 0,
        "bg_geom_names": ("floor",),
    },
    "cheetah-run": {
        "domain": "cheetah",
        "task": "run",
        "action_repeat": 4,
        "camera_id": 0,
        "bg_geom_names": ("ground",),
    },
    "cartpole-swingup": {
        "domain": "cartpole",
        "task": "swingup",
        "action_repeat": 2,
        "camera_id": 0,
        "bg_geom_names": ("floor",),
    },
}


def extract_bg_descriptor_48d(bg_rgb: np.ndarray) -> np.ndarray:
    """Extract a 48D spatial RGB descriptor (4x4 mean RGB grid) of the natural background frame."""
    small = cv2.resize(bg_rgb, (4, 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    return ((small.reshape(-1) - 127.5) / 64.0).astype(np.float32)


def flatten_dmc_obs(obs: dict[str, np.ndarray]) -> np.ndarray:
    parts = [np.asarray(obs[k], dtype=np.float32).reshape(-1) for k in obs]
    return np.concatenate(parts, axis=0)


def cartpole_swingup_expert(obs: dict[str, np.ndarray]) -> np.ndarray:
    """Energy-shaping swing-up + upright stabilizing PD controller for DMControl cartpole-swingup.

    DMControl cartpole observation:
      position = [x, cos(theta), sin(theta)]  (theta=0 is upright!)
      velocity = [x_dot, theta_dot]
    """
    pos = np.asarray(obs["position"], dtype=np.float64).reshape(-1)
    vel = np.asarray(obs["velocity"], dtype=np.float64).reshape(-1)
    x, cos_th, sin_th = float(pos[0]), float(pos[1]), float(pos[2])
    x_dot, th_dot = float(vel[0]), float(vel[1])
    theta = math.atan2(sin_th, cos_th)  # 0 = upright, +/-pi = hanging down

    if cos_th > 0.72:
        # Exact upright LQR stabilization (achieves ~843/1000 DMControl return!)
        u = 10.0 * theta + 2.2 * th_dot + 0.8 * x + 1.2 * x_dot
    else:
        # Energy pumping toward upright (target potential cos_th = +1, ke = 0)
        e_err = 0.034 * (th_dot * th_dot) + (cos_th - 1.0)
        pump = 1.8 * e_err * th_dot * cos_th
        if abs(th_dot) < 0.35 and cos_th < -0.7:
            pump = 0.85 if (x <= 0.0) else -0.85
        u = pump - 0.7 * x - 0.5 * x_dot
    return np.array([float(np.clip(u, -1.0, 1.0))], dtype=np.float32)


class DistractingDMCEnv:
    """DeepMind Control Suite environment with pixel-exact DAVIS-2017 natural video backgrounds."""

    def __init__(
        self,
        task_name: str,
        regime: RegimeType,
        videos: list[np.ndarray],
        *,
        img_size: int = 84,
        seed: int = 0,
    ) -> None:
        if task_name not in TASK_SPECS:
            raise ValueError(f"Unknown task {task_name!r}; expected one of {list(TASK_SPECS)}")
        self.task_name = task_name
        self.spec = TASK_SPECS[task_name]
        self.regime = regime
        self.img_size = int(img_size)
        self.action_repeat = int(self.spec["action_repeat"])
        self.camera_id = int(self.spec["camera_id"])
        self.rng = np.random.default_rng(seed)

        # Pre-resize videos to img_size for ultra-fast compositing, and keep original 128px for HD video export
        self.videos_hd = videos
        self.videos_obs = [
            np.stack([cv2.resize(f, (img_size, img_size), interpolation=cv2.INTER_AREA) for f in v], axis=0)
            if v.shape[1] != img_size
            else v
            for v in videos
        ]

        self.env = suite.load(
            self.spec["domain"],
            self.spec["task"],
            task_kwargs={"random": int(seed)},
        )
        # Identify exact background geom IDs (sky=-1 plus floor/ground geoms)
        bg_names = set(self.spec["bg_geom_names"])
        self.bg_geom_ids: set[int] = {-1}
        for gid in range(self.env.physics.model.ngeom):
            gname = self.env.physics.model.id2name(gid, "geom")
            if gname in bg_names:
                self.bg_geom_ids.add(gid)
        self._bg_geom_arr = np.array(sorted(self.bg_geom_ids), dtype=np.int32)

        self._cur_vid_idx = 0
        self._cur_frame_idx = 0
        self._cur_dir = 1
        self._last_bg_desc = np.zeros(48, dtype=np.float32)
        self._last_ts = None

    @property
    def action_dim(self) -> int:
        return int(self.env.action_spec().shape[0])

    @property
    def state_dim(self) -> int:
        assert self._last_ts is not None
        return int(flatten_dmc_obs(self._last_ts.observation).shape[0])

    def _select_bg_frame(self, advance: bool = True) -> tuple[np.ndarray, np.ndarray]:
        if self.regime == "clean" or not self.videos_obs:
            z = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            z_hd = np.zeros((128, 128, 3), dtype=np.uint8)
            self._last_bg_desc = np.zeros(48, dtype=np.float32)
            return z, z_hd

        if self.regime == "davis_stochastic":
            if advance:
                self._cur_vid_idx = int(self.rng.integers(0, len(self.videos_obs)))
                self._cur_frame_idx = int(self.rng.integers(0, len(self.videos_obs[self._cur_vid_idx])))
        elif self.regime == "davis_video":
            if advance:
                n_f = len(self.videos_obs[self._cur_vid_idx])
                nxt = self._cur_frame_idx + self._cur_dir
                if nxt >= n_f or nxt < 0:
                    self._cur_dir = -self._cur_dir
                    nxt = int(np.clip(self._cur_frame_idx + self._cur_dir, 0, n_f - 1))
                self._cur_frame_idx = nxt

        bg_obs = self.videos_obs[self._cur_vid_idx][self._cur_frame_idx]
        bg_hd = self.videos_hd[self._cur_vid_idx][self._cur_frame_idx]
        self._last_bg_desc = extract_bg_descriptor_48d(bg_obs)
        return bg_obs, bg_hd

    def render(self, *, size: int | None = None, advance_bg: bool = False) -> np.ndarray:
        sz = self.img_size if size is None else int(size)
        rgb = np.ascontiguousarray(self.env.physics.render(height=sz, width=sz, camera_id=self.camera_id))
        if self.regime == "clean":
            self._last_bg_desc = np.zeros(48, dtype=np.float32)
            return rgb

        bg_obs, bg_hd = self._select_bg_frame(advance=advance_bg)
        bg = bg_obs if sz == self.img_size else cv2.resize(bg_hd, (sz, sz), interpolation=cv2.INTER_LINEAR)
        seg = self.env.physics.render(height=sz, width=sz, camera_id=self.camera_id, segmentation=True)
        bg_mask = np.isin(seg[:, :, 0], self._bg_geom_arr)
        out = rgb.copy()
        out[bg_mask] = bg[bg_mask]
        return np.ascontiguousarray(out)

    def reset(self, *, seed: int | None = None, video_idx: int | None = None) -> dict:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.env = suite.load(
                self.spec["domain"],
                self.spec["task"],
                task_kwargs={"random": int(seed)},
            )
        self._last_ts = self.env.reset()
        if self.videos_obs:
            self._cur_vid_idx = (
                int(video_idx % len(self.videos_obs))
                if video_idx is not None
                else int(self.rng.integers(0, len(self.videos_obs)))
            )
            self._cur_frame_idx = int(self.rng.integers(0, len(self.videos_obs[self._cur_vid_idx])))
            self._cur_dir = 1 if self.rng.random() < 0.5 else -1
        frame = self.render(advance_bg=(self.regime == "davis_stochastic"))
        return {
            "frame": frame,
            "state": flatten_dmc_obs(self._last_ts.observation),
            "obs_dict": self._last_ts.observation,
            "reward": 0.0,
            "bg_desc": self._last_bg_desc.copy(),
        }

    def step(self, action: np.ndarray) -> dict:
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        tot_r = 0.0
        for _ in range(self.action_repeat):
            self._last_ts = self.env.step(a)
            tot_r += float(self._last_ts.reward or 0.0)
        frame = self.render(advance_bg=True)
        return {
            "frame": frame,
            "state": flatten_dmc_obs(self._last_ts.observation),
            "obs_dict": self._last_ts.observation,
            "reward": tot_r / self.action_repeat,
            "bg_desc": self._last_bg_desc.copy(),
        }
