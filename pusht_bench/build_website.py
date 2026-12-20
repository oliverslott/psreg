"""Builds the self-contained 4-regime local HTML comparison website (`pusht_website/index.html`).

Reads `pusht_website/data/results.json` and embeds metrics inline so the site works
100% offline via direct `file://` opening with zero CORS or CDN dependencies, paired
with 64 crisp 20 FPS HD H.264 MP4 videos across all 4 PushT regimes using ONE SINGLE
DEFAULT CONFIGURATION EVERYWHERE (`PSReg()`, `SIGReg(0.08)`, `VICReg(1, 1, 0.04)`):
  1. Static Wallpaper + Noisy-TV (Online JEPA, Zero ImageNet, D=32 — Caveat 1 + 2 joint test)
  2. Keypoints + Noisy-TV (EMA JEPA, Zero ImageNet, D=64 — Caveat 2 EMA zero-leak + rollout test)
  3. Semantic Clutter (Pure Pixels + Frozen ResNet-18, Online JEPA, D=64)
  4. Clean PushT (Pure Pixels + Frozen ResNet-18, Online JEPA, D=48 — clean control)
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = ROOT / "pusht_website"
RESULTS_JSON = SITE_DIR / "data" / "results.json"
OUT_HTML = SITE_DIR / "index.html"


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>PSReg v2 vs. SIGReg &amp; VICReg — PushT 4-Regime HD Benchmark</title>
<style>
  :root {
    --bg: #0b1120;
    --surface: #111827;
    --surface-2: #1a2336;
    --border: #263249;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --sig: #ef4444;
    --vic: #f59e0b;
    --psr: #10b981;
    --cyan: #22d3ee;
    --accent: #38bdf8;
    --radius: 14px;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(1200px 600px at 50% -120px, #16233d 0%, var(--bg) 60%);
    color: var(--text);
    line-height: 1.55;
    padding-bottom: 64px;
  }
  .container { max-width: 1260px; margin: 0 auto; padding: 0 24px; }

  header {
    padding: 36px 0 22px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 22px;
  }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
  .badge {
    font-size: 12px; font-weight: 600; letter-spacing: 0.03em;
    padding: 4px 11px; border-radius: 999px;
    background: rgba(56, 189, 248, 0.12); color: var(--accent);
    border: 1px solid rgba(56, 189, 248, 0.25);
  }
  .badge.green { background: rgba(16, 185, 129, 0.14); color: #34d399; border-color: rgba(16, 185, 129, 0.3); }
  .badge.gold { background: rgba(245, 158, 11, 0.14); color: #fbbf24; border-color: rgba(245, 158, 11, 0.3); }
  h1 { font-size: clamp(26px, 3.6vw, 40px); font-weight: 800; letter-spacing: -0.025em; margin-bottom: 10px; }
  h1 span { background: linear-gradient(90deg, #34d399, #38bdf8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
  .subtitle { color: var(--muted); max-width: 980px; font-size: 14.8px; }

  /* 4-Regime Switcher */
  .mode-bar {
    display: flex; flex-direction: column; gap: 12px;
    margin-bottom: 22px;
    background: var(--surface); border: 1px solid var(--border);
    padding: 14px 16px; border-radius: var(--radius);
  }
  .segmented {
    display: inline-flex; flex-wrap: wrap; background: var(--bg); padding: 4px;
    border-radius: 10px; border: 1px solid var(--border); gap: 4px; align-self: flex-start;
  }
  .seg-btn {
    border: none; background: transparent; color: var(--muted);
    font-weight: 600; font-size: 13.2px; padding: 8px 14px;
    border-radius: 7px; cursor: pointer; transition: all 0.18s ease;
  }
  .seg-btn:hover { color: var(--text); }
  .seg-btn.active {
    background: linear-gradient(135deg, #059669, #0284c7);
    color: #fff; box-shadow: 0 2px 12px rgba(16, 185, 129, 0.28);
  }
  .mode-desc { font-size: 13.5px; color: var(--muted); }
  .mode-desc strong { color: var(--text); }

  /* KPI Cards */
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 14px; margin-bottom: 26px;
  }
  .kpi {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 16px 18px;
  }
  .kpi-title { font-size: 11.6px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-bottom: 10px; }
  .kpi-rows { display: flex; flex-direction: column; gap: 6px; }
  .kpi-row { display: flex; align-items: center; justify-content: space-between; font-size: 13.8px; }
  .kpi-val { font-variant-numeric: tabular-nums; font-weight: 700; }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 7px; }
  .dot.sig { background: var(--sig); }
  .dot.vic { background: var(--vic); }
  .dot.psr { background: var(--psr); }
  .kpi-note { font-size: 11.5px; color: var(--muted); margin-top: 8px; padding-top: 8px; border-top: 1px solid rgba(255,255,255,0.06); }

  section { margin-bottom: 34px; }
  .section-head {
    display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between;
    gap: 10px; margin-bottom: 14px;
  }
  h2 { font-size: 20px; font-weight: 700; letter-spacing: -0.015em; }
  .section-sub { font-size: 13.5px; color: var(--muted); }

  /* Video Theatre */
  .theatre {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 18px;
  }
  .theatre-top {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; margin-bottom: 14px;
  }
  .ep-tabs { display: flex; flex-wrap: wrap; gap: 6px; }
  .ep-btn {
    border: 1px solid var(--border); background: var(--surface-2); color: var(--muted);
    font-size: 13px; font-weight: 600; padding: 7px 13px; border-radius: 8px;
    cursor: pointer; transition: all 0.15s;
  }
  .ep-btn:hover { color: var(--text); border-color: #475569; }
  .ep-btn.active { background: #1e293b; color: #fff; border-color: var(--accent); }

  .controls-bar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    background: var(--bg); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px 14px; margin-bottom: 16px;
  }
  .ctrl-btn {
    border: 1px solid var(--border); background: var(--surface-2); color: var(--text);
    font-weight: 600; font-size: 13px; padding: 6px 14px; border-radius: 7px;
    cursor: pointer; transition: all 0.15s;
  }
  .ctrl-btn:hover { border-color: var(--accent); }
  .ctrl-btn.primary { background: var(--psr); border-color: var(--psr); color: #042f2e; }
  .ctrl-btn.primary:hover { filter: brightness(1.08); }
  .scrubber-wrap { flex: 1; min-width: 180px; display: flex; align-items: center; gap: 10px; }
  input[type="range"] { flex: 1; accent-color: var(--psr); cursor: pointer; }
  .time-lbl { font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; min-width: 78px; text-align: right; }
  select.speed-sel {
    background: var(--surface-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 8px; font-size: 12.5px; cursor: pointer;
  }

  .video-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
  @media (max-width: 900px) { .video-grid { grid-template-columns: 1fr; } }
  .vid-card {
    background: var(--bg); border: 1px solid var(--border);
    border-radius: 12px; overflow: hidden; display: flex; flex-direction: column;
  }
  .vid-card.winner { border-color: rgba(16, 185, 129, 0.55); box-shadow: 0 0 24px rgba(16, 185, 129, 0.12); }
  .vid-card video { width: 100%; display: block; background: #0f172a; }
  .vid-meta {
    padding: 10px 13px; display: flex; flex-direction: column; gap: 6px;
    border-top: 1px solid var(--border);
  }
  .vid-head { display: flex; align-items: center; justify-content: space-between; }
  .vid-name { font-weight: 700; font-size: 14px; display: flex; align-items: center; }
  .vid-tag {
    font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px;
    background: rgba(255,255,255,0.06); color: var(--muted);
  }
  .vid-tag.win { background: rgba(16, 185, 129, 0.16); color: #34d399; }
  .vid-stats { display: flex; justify-content: space-between; font-size: 12.5px; color: var(--muted); font-variant-numeric: tabular-nums; }
  .vid-stats strong { color: var(--text); }

  .merged-wrap { display: none; }
  .merged-wrap.active { display: block; }
  .merged-wrap video { width: 100%; border-radius: 10px; border: 1px solid var(--border); background: #0a0f1c; }

  .legend-strip {
    margin-top: 14px; padding: 10px 14px; border-radius: 9px;
    background: rgba(34, 211, 238, 0.08); border: 1px solid rgba(34, 211, 238, 0.22);
    font-size: 12.8px; color: #cbd5e1; display: flex; flex-wrap: wrap; gap: 14px; align-items: center;
  }
  .legend-item { display: inline-flex; align-items: center; gap: 6px; }
  .swatch { width: 11px; height: 11px; border-radius: 3px; display: inline-block; }

  /* Charts */
  .charts-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 920px) { .charts-grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 18px;
  }
  .card h3 { font-size: 15.5px; font-weight: 700; margin-bottom: 4px; }
  .card .card-sub { font-size: 12.5px; color: var(--muted); margin-bottom: 12px; }
  .chart-box svg { width: 100%; height: auto; display: block; }

  /* Tables */
  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12.6px; font-variant-numeric: tabular-nums; }
  th, td { padding: 9px 8px; text-align: right; border-bottom: 1px solid var(--border); white-space: nowrap; }
  th:first-child, td:first-child { text-align: left; }
  th { font-size: 10.8px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); font-weight: 600; background: rgba(255,255,255,0.02); }
  tr.row-psr td { background: rgba(16, 185, 129, 0.06); }
  tr.mode-sep td { border-top: 2px solid #334155; }
  .best { color: #34d399; font-weight: 700; }
  .bad { color: #f87171; font-weight: 600; }

  footer {
    margin-top: 32px; padding-top: 20px; border-top: 1px solid var(--border);
    font-size: 13px; color: var(--muted); display: flex; flex-wrap: wrap;
    justify-content: space-between; gap: 12px;
  }
  code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    background: rgba(255,255,255,0.07); padding: 2px 6px; border-radius: 5px; font-size: 12.5px; color: #e2e8f0;
  }
</style>
</head>
<body>
<div class="container">
  <header>
    <div class="badges">
      <span class="badge green">PSReg v2 (25/25 Red-Team)</span>
      <span class="badge gold">ONE Default Config Everywhere</span>
      <span class="badge">4-Regime Pymunk PushT</span>
      <span class="badge">64 HD 20 FPS Videos</span>
      <span class="badge" id="gpu-badge">RTX 3080</span>
    </div>
    <h1><span>PSReg v2</span> vs. SIGReg &amp; VICReg on PushT</h1>
    <p class="subtitle">
      Every method runs with <strong>ONE single default configuration</strong> (<code>PSReg()</code>, <code>SIGReg(lambd=0.08)</code>, <code>VICReg(1, 1, 0.04)</code> — zero per-task tuning!) across four PushT regimes:
      <strong>(1) Static Wallpaper + Noisy-TV</strong> (joint resting-object vs. wallpaper + TV test),
      <strong>(2) Keypoints + Noisy-TV (EMA)</strong> (zero EMA noise echo + rollout stability),
      <strong>(3) Pure-Pixel Semantic Clutter</strong> (frozen ResNet-18), and
      <strong>(4) Clean PushT</strong> control.
    </p>
  </header>

  <!-- 4-Regime Switcher -->
  <div class="mode-bar">
    <div class="segmented" role="tablist">
      <button class="seg-btn active" id="btn-static_tv" onclick="setMode('static_tv')">1. Static Wallpaper + Noisy-TV (Online)</button>
      <button class="seg-btn" id="btn-keypoints_tv" onclick="setMode('keypoints_tv')">2. Keypoints + Noisy-TV (EMA)</button>
      <button class="seg-btn" id="btn-semantic" onclick="setMode('semantic')">3. Semantic Clutter (ResNet-18)</button>
      <button class="seg-btn" id="btn-clean" onclick="setMode('clean')">4. Clean PushT (Control)</button>
    </div>
    <div class="mode-desc" id="mode-desc"></div>
  </div>

  <!-- KPI Summary Strip -->
  <div class="kpi-grid" id="kpi-grid"></div>

  <!-- Interactive Video Theatre -->
  <section>
    <div class="section-head">
      <h2>HD Closed-Loop Rollout Videos (20 FPS, 384&times;384 Arena)</h2>
      <span class="section-sub">All 3 models start from the exact same pose and act strictly from frozen latent representations <code>z_t</code>.</span>
    </div>
    <div class="theatre">
      <div class="theatre-top">
        <div class="ep-tabs" id="ep-tabs"></div>
        <div class="segmented">
          <button class="seg-btn active" id="view-grid-btn" onclick="setView('grid')" style="padding:5px 12px;font-size:12.5px;">3-Panel Synced</button>
          <button class="seg-btn" id="view-merged-btn" onclick="setView('merged')" style="padding:5px 12px;font-size:12.5px;">Merged HD Strip MP4</button>
        </div>
      </div>

      <div class="controls-bar">
        <button class="ctrl-btn primary" id="play-btn" onclick="togglePlay()">&#9654; Play</button>
        <button class="ctrl-btn" onclick="restartVideos()">&#8634; Restart</button>
        <div class="scrubber-wrap">
          <input type="range" id="scrubber" min="0" max="1000" value="0" oninput="scrubTo(this.value)" />
          <span class="time-lbl" id="time-lbl">0.0s / 0.0s</span>
        </div>
        <select class="speed-sel" id="speed-sel" onchange="setSpeed(this.value)">
          <option value="0.5">0.5&times;</option>
          <option value="1" selected>1.0&times;</option>
          <option value="1.5">1.5&times;</option>
          <option value="2">2.0&times;</option>
        </select>
        <label style="font-size:12.5px;color:var(--muted);display:flex;align-items:center;gap:5px;cursor:pointer;">
          <input type="checkbox" id="loop-chk" checked onchange="setLoop(this.checked)" /> Loop
        </label>
      </div>

      <div class="video-grid" id="video-grid">
        <div class="vid-card" id="card-SIGReg">
          <video id="vid-SIGReg" muted playsinline loop preload="auto"></video>
          <div class="vid-meta">
            <div class="vid-head">
              <span class="vid-name"><span class="dot sig"></span>SIGReg (LeJEPA)</span>
              <span class="vid-tag">Raw Spread</span>
            </div>
            <div class="vid-stats" id="stats-SIGReg"></div>
          </div>
        </div>
        <div class="vid-card" id="card-VICReg">
          <video id="vid-VICReg" muted playsinline loop preload="auto"></video>
          <div class="vid-meta">
            <div class="vid-head">
              <span class="vid-name"><span class="dot vic"></span>VICReg</span>
              <span class="vid-tag">Raw Spread</span>
            </div>
            <div class="vid-stats" id="stats-VICReg"></div>
          </div>
        </div>
        <div class="vid-card winner" id="card-PSReg">
          <video id="vid-PSReg" muted playsinline loop preload="auto"></video>
          <div class="vid-meta">
            <div class="vid-head">
              <span class="vid-name"><span class="dot psr"></span>PSReg v2 (Ours)</span>
              <span class="vid-tag win">Default PSReg()</span>
            </div>
            <div class="vid-stats" id="stats-PSReg"></div>
          </div>
        </div>
      </div>

      <div class="merged-wrap" id="merged-wrap">
        <video id="vid-merged" muted playsinline loop controls preload="auto"></video>
      </div>

      <div class="legend-strip">
        <span class="legend-item"><span class="swatch" style="background:#22c55e;"></span><strong>Emerald T</strong>: Target goal zone</span>
        <span class="legend-item"><span class="swatch" style="background:#29384e;border:1px solid #fbbf24;"></span><strong>Slate T + Gold Bar / Coral Dot</strong>: Rigid T-block</span>
        <span class="legend-item"><span class="swatch" style="background:transparent;border:2px solid #22d3ee;"></span><strong>Cyan Outline &amp; Ring</strong>: Frozen-latent belief decoded from <code>z_t</code></span>
        <span class="legend-item"><span class="swatch" style="background:#2563eb;border-radius:50%;"></span><strong>Blue Circle + Trail</strong>: Action-controlled pusher</span>
      </div>
    </div>
  </section>

  <!-- Quantitative Charts -->
  <section>
    <div class="section-head">
      <h2>Quantitative Analysis (16 Held-Out Episodes + 60 Held-Out Probe Trajectories)</h2>
      <span class="section-sub" id="quant-sub">Frozen probes + 140-step closed-loop PushT docking accuracy.</span>
    </div>
    <div class="charts-grid">
      <div class="card">
        <h3>Closed-Loop Goal Overlap (IoU) Over Episode Steps</h3>
        <div class="card-sub">Mean &plusmn; 0.5&sigma; band across all 16 held-out starting poses (higher is better).</div>
        <div class="chart-box" id="chart-iou"></div>
      </div>
      <div class="card">
        <h3>Frozen Representation Quality &amp; Distractor Rejection (R&sup2;)</h3>
        <div class="card-sub">High T-block position/rotation/agent R&sup2; and low wallpaper &amp; TV/clutter leakage.</div>
        <div class="chart-box" id="chart-probes"></div>
      </div>
    </div>
  </section>

  <!-- Unified 4-Regime Comparison Table -->
  <section>
    <div class="section-head">
      <h2>Complete 4-Regime Benchmark Table (Single Default Config Everywhere)</h2>
      <span class="section-sub">Canonical <code>SIGReg(0.08)</code>, <code>VICReg(1, 1, 0.04)</code>, and default <code>PSReg()</code> v2 across all four PushT regimes.</span>
    </div>
    <div class="card table-wrap" id="full-table"></div>
  </section>

  <footer>
    <div>Generated by <code>pusht_bench/train_and_eval.py</code> &amp; <code>pusht_bench/build_website.py</code> — standalone drop-in <code>PSReg v2</code> in <code>psreg.py</code>.</div>
    <div id="cfg-footer"></div>
  </footer>
</div>

<script>
const DATA = __RESULTS_JSON__;

let currentMode = "static_tv";
let currentEpIdx = 0;
let currentView = "grid";
let isPlaying = false;
let rafId = null;

const MODES = ["static_tv", "keypoints_tv", "semantic", "clean"];
const MODE_SHORT = {
  static_tv: "STATIC + TV (Online)",
  keypoints_tv: "KEYPOINTS + TV (EMA)",
  semantic: "SEMANTIC CLUTTER (ResNet)",
  clean: "CLEAN (ResNet)"
};
const METHODS = ["SIGReg", "VICReg", "PSReg"];
const DISP = { SIGReg: "SIGReg", VICReg: "VICReg", PSReg: "PSReg v2" };
const COLORS = { SIGReg: "#ef4444", VICReg: "#f59e0b", PSReg: "#10b981" };

function pct(v) { return (v * 100).toFixed(1) + "%"; }
function f3(v) { return Number(v).toFixed(3); }

function getGridVideos() { return METHODS.map(m => document.getElementById("vid-" + m)); }
function getActiveVideos() { return currentView === "grid" ? getGridVideos() : [document.getElementById("vid-merged")]; }

function setMode(mode) {
  currentMode = mode;
  MODES.forEach(k => document.getElementById("btn-" + k).classList.toggle("active", k === mode));
  const raw = DATA.modes[mode].raw_input || {};
  const meta = DATA.modes[mode].meta || {};
  const descs = {
    static_tv: `<strong>Static Wallpaper + Live Noisy-TV (Online JEPA, D=${meta.latent_dim}, Zero ImageNet, Default <code>PSReg()</code>):</strong> 20D T-block keypoints + pusher orthogonally mixed with BOTH a 12D episode-static tabletop wallpaper (raw R&sup2; = ${f3(raw.static_r2 || 1.0)}) AND 48D live corner Noisy-TV (raw R&sup2; = ${f3(raw.distractor_r2)}). Directly tests Caveat 1 + 2 together: <code>SIGReg</code> and <code>VICReg</code> get hijacked by the static wallpaper and completely lose T-block rotation — even with an MLP readout — while default <code>PSReg v2</code> preserves the resting T-block, rejects both distractors, and docks cleanly.`,
    keypoints_tv: `<strong>From-Scratch Keypoints + Live Noisy-TV (EMA JEPA, D=${meta.latent_dim}, Zero ImageNet, Linear Ridge Readout):</strong> 20D T-block keypoints + pusher orthogonally mixed with 48D live full-canvas LED Noisy-TV pixels (raw TV R&sup2; = ${f3(raw.distractor_r2)}). Directly tests Caveat 2: <code>PSReg v2</code> eliminates EMA noise echo (~0% MLP TV leak) AND fixes multi-step EMA rollout stability, whereas <code>SIGReg</code> and <code>VICReg</code> leak massive TV static.`,
    semantic: `<strong>Pure-Pixel Semantic-Clutter PushT (Frozen ResNet-18 2048D, Online JEPA, D=${meta.latent_dim}, Default <code>PSReg()</code>):</strong> 6 vivid randomly morphing geometric distractor props around the tabletop border — strongly encoded even by ImageNet-pretrained <code>ResNet-18</code> (raw clutter R&sup2; = <strong>${f3(raw.distractor_r2)}</strong>). Proves a frozen vision backbone does <em>not</em> save raw-spread regularizers from semantic distractors.`,
    clean: `<strong>Clean PushT Control (Frozen ResNet-18 2048D, Online JEPA, D=${meta.latent_dim}, Default <code>PSReg()</code>):</strong> Sterile white studio tabletop with zero distractors (raw pos=${f3(raw.pos_r2)}, rot=${f3(raw.rot_r2)}). Verifies zero clean-task penalty with the exact same default <code>PSReg()</code>.`
  };
  document.getElementById("mode-desc").innerHTML = descs[mode];
  document.getElementById("quant-sub").textContent =
    `${meta.train_eps} train eps · ${meta.steps} steps · D=${meta.latent_dim} · ${meta.use_ema ? "EMA Target (tau=0.99)" : "Online (No EMA)"} · Readout: ${meta.readout}`;
  renderKPIs();
  renderEpisodeTabs();
  loadEpisode(currentEpIdx);
  renderIoUChart();
  renderProbeChart();
}

function setView(view) {
  pauseAll();
  currentView = view;
  document.getElementById("view-grid-btn").classList.toggle("active", view === "grid");
  document.getElementById("view-merged-btn").classList.toggle("active", view === "merged");
  document.getElementById("video-grid").style.display = view === "grid" ? "grid" : "none";
  document.getElementById("merged-wrap").classList.toggle("active", view === "merged");
  loadEpisode(currentEpIdx);
}

function renderKPIs() {
  const m = DATA.modes[currentMode];
  const cl = m.control, pr = m.probes, meta = m.meta;
  const isClean = currentMode === "clean";
  const isStatic = currentMode === "static_tv";

  let card3;
  if (isClean) {
    card3 = {
      title: "Success Rate (Peak IoU ≥ 70%) ↑",
      vals: METHODS.map(k => ({ k, txt: pct(cl[k].success_70) + "  (≥80%: " + pct(cl[k].success_80) + ")" })),
      note: "Fraction of 16 held-out poses cleanly solved."
    };
  } else if (isStatic) {
    card3 = {
      title: "Wallpaper (Lin) & TV (MLP) Leak ↓",
      vals: METHODS.map(k => ({ k, txt: f3(pr[k].static_r2_lin) + "  /  " + f3(pr[k].distractor_r2_mlp) })),
      note: "Lower is better (raw wallpaper R² = 1.000, raw TV R² = 1.000)."
    };
  } else {
    card3 = {
      title: meta.distractor_label + " R² (MLP / Lin) ↓",
      vals: METHODS.map(k => ({ k, txt: f3(pr[k].distractor_r2_mlp) + "  /  " + f3(pr[k].distractor_r2_lin) })),
      note: "Lower is better (raw input distractor R² = " + f3(m.raw_input.distractor_r2) + ")."
    };
  }

  const cards = [
    {
      title: "Peak Closed-Loop IoU (16 eps) ↑",
      vals: METHODS.map(k => ({ k, txt: pct(cl[k].max_iou_mean) + " (±" + pct(cl[k].max_iou_std) + ")" })),
      note: "Final IoU — SIGReg: " + pct(cl.SIGReg.final_iou_mean) + " | VICReg: " + pct(cl.VICReg.final_iou_mean) + " | PSReg v2: " + pct(cl.PSReg.final_iou_mean)
    },
    {
      title: "T-Block Rotation R² (Frozen) ↑",
      vals: METHODS.map(k => ({ k, txt: f3(pr[k].block_rot_r2_ro) + "  (lin " + f3(pr[k].block_rot_r2_lin) + ")" })),
      note: "4-Step Rollout R² — " + METHODS.map(k => DISP[k] + ": " + f3(pr[k].rollout4_r2)).join(" | ")
    },
    card3,
    {
      title: "Live Belief Error (Pos / Angle) ↓",
      vals: METHODS.map(k => ({ k, txt: cl[k].mean_pose_err_px.toFixed(1) + "px  /  " + cl[k].mean_ang_err_deg.toFixed(1) + "°" })),
      note: "Cyan belief accuracy across 16×140 steps (Succ ≥70%: " +
        METHODS.map(k => DISP[k] + " " + pct(cl[k].success_70)).join(", ") + ")."
    }
  ];
  document.getElementById("kpi-grid").innerHTML = cards.map(c => `
    <div class="kpi">
      <div class="kpi-title">${c.title}</div>
      <div class="kpi-rows">
        ${c.vals.map(r => `
          <div class="kpi-row">
            <span><span class="dot ${r.k === 'SIGReg' ? 'sig' : r.k === 'VICReg' ? 'vic' : 'psr'}"></span>${DISP[r.k]}</span>
            <span class="kpi-val" style="color:${COLORS[r.k]}">${r.txt}</span>
          </div>
        `).join("")}
      </div>
      <div class="kpi-note">${c.note}</div>
    </div>
  `).join("");
}

function renderEpisodeTabs() {
  const eps = DATA.modes[currentMode].showcase;
  document.getElementById("ep-tabs").innerHTML = eps.map((ep, i) => `
    <button class="ep-btn ${i === currentEpIdx ? 'active' : ''}" onclick="loadEpisode(${i})">
      Ep ${ep.id}: ${ep.name}
    </button>
  `).join("");
}

function loadEpisode(idx) {
  pauseAll();
  currentEpIdx = idx;
  renderEpisodeTabs();
  const ep = DATA.modes[currentMode].showcase[idx];
  const spd = parseFloat(document.getElementById("speed-sel").value);
  const lp = document.getElementById("loop-chk").checked;

  METHODS.forEach(m => {
    const v = document.getElementById("vid-" + m);
    v.src = ep.videos[m];
    v.playbackRate = spd;
    v.loop = lp;
    v.load();
    const st = ep.metrics[m];
    document.getElementById("stats-" + m).innerHTML = `
      <span>Peak <strong>${pct(st.max_iou)}</strong> (Fin <strong>${pct(st.final_iou)}</strong>)</span>
      <span>Err <strong>${st.mean_pose_err_px.toFixed(1)}px / ${st.mean_ang_err_deg.toFixed(1)}°</strong></span>
    `;
  });

  const vm = document.getElementById("vid-merged");
  vm.src = ep.videos.sidebyside;
  vm.playbackRate = spd;
  vm.loop = lp;
  vm.load();
  document.getElementById("scrubber").value = 0;
  document.getElementById("time-lbl").textContent = "0.0s / 0.0s";
}

function togglePlay() { if (isPlaying) { pauseAll(); } else { playAll(); } }
function playAll() {
  const vids = getActiveVideos();
  const spd = parseFloat(document.getElementById("speed-sel").value);
  vids.forEach(v => { v.playbackRate = spd; v.play().catch(() => {}); });
  isPlaying = true;
  document.getElementById("play-btn").innerHTML = "&#10074;&#10074; Pause";
  tickScrubber();
}
function pauseAll() {
  getGridVideos().concat([document.getElementById("vid-merged")]).forEach(v => v.pause());
  isPlaying = false;
  document.getElementById("play-btn").innerHTML = "&#9654; Play";
  if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
}
function restartVideos() { getActiveVideos().forEach(v => { v.currentTime = 0; }); playAll(); }
function scrubTo(val) {
  const vids = getActiveVideos(), ref = vids[0];
  if (!ref || !ref.duration || isNaN(ref.duration)) return;
  const t = (val / 1000) * ref.duration;
  vids.forEach(v => { if (v.duration) v.currentTime = Math.min(t, v.duration); });
  document.getElementById("time-lbl").textContent = t.toFixed(1) + "s / " + ref.duration.toFixed(1) + "s";
}
function setSpeed(val) {
  const spd = parseFloat(val);
  getGridVideos().concat([document.getElementById("vid-merged")]).forEach(v => { v.playbackRate = spd; });
}
function setLoop(checked) {
  getGridVideos().concat([document.getElementById("vid-merged")]).forEach(v => { v.loop = checked; });
}
function tickScrubber() {
  if (!isPlaying) return;
  const vids = getActiveVideos(), ref = vids[0];
  if (ref && ref.duration && !isNaN(ref.duration)) {
    document.getElementById("scrubber").value = Math.round((ref.currentTime / ref.duration) * 1000);
    document.getElementById("time-lbl").textContent = ref.currentTime.toFixed(1) + "s / " + ref.duration.toFixed(1) + "s";
    if (currentView === "grid") {
      for (let i = 1; i < vids.length; i++) {
        if (Math.abs(vids[i].currentTime - ref.currentTime) > 0.06) vids[i].currentTime = ref.currentTime;
      }
    }
  }
  rafId = requestAnimationFrame(tickScrubber);
}

function renderIoUChart() {
  const cl = DATA.modes[currentMode].control;
  const W = 540, H = 260, padL = 46, padR = 16, padT = 20, padB = 34;
  const pw = W - padL - padR, ph = H - padT - padB;
  const T = cl.PSReg.curve_mean.length - 1;
  const xOf = t => padL + (t / T) * pw;
  const yOf = v => padT + (1 - Math.max(0, Math.min(1, v))) * ph;

  let gridSvg = "";
  for (let i = 0; i <= 4; i++) {
    const gv = i / 4, gy = yOf(gv);
    gridSvg += `<line x1="${padL}" y1="${gy}" x2="${W-padR}" y2="${gy}" stroke="#1e293b" stroke-width="1"/>`;
    gridSvg += `<text x="${padL-8}" y="${gy+4}" fill="#94a3b8" font-size="11" text-anchor="end">${(gv*100).toFixed(0)}%</text>`;
  }
  for (let t = 0; t <= T; t += Math.max(1, Math.round(T / 4))) {
    gridSvg += `<text x="${xOf(t)}" y="${H-10}" fill="#94a3b8" font-size="11" text-anchor="middle">${t}</text>`;
  }
  gridSvg += `<text x="${padL + pw/2}" y="${H-1}" fill="#64748b" font-size="10.5" text-anchor="middle">Closed-Loop Step (20 FPS)</text>`;

  let seriesSvg = "";
  METHODS.forEach(m => {
    const mu = cl[m].curve_mean, sd = cl[m].curve_std;
    const upper = mu.map((v, i) => `${xOf(i).toFixed(1)},${yOf(Math.min(1, v + 0.5*sd[i])).toFixed(1)}`).join(" ");
    const lower = mu.map((v, i) => `${xOf(i).toFixed(1)},${yOf(Math.max(0, v - 0.5*sd[i])).toFixed(1)}`).reverse().join(" ");
    const line = mu.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
    seriesSvg += `<polygon points="${upper} ${lower}" fill="${COLORS[m]}" opacity="0.14"/>`;
    seriesSvg += `<polyline points="${line}" fill="none" stroke="${COLORS[m]}" stroke-width="${m === 'PSReg' ? 3 : 2.2}" stroke-linejoin="round"/>`;
  });
  const legend = METHODS.map((m, i) => `
    <g transform="translate(${padL + 10 + i*108}, ${padT + 4})">
      <line x1="0" y1="5" x2="18" y2="5" stroke="${COLORS[m]}" stroke-width="3"/>
      <text x="23" y="9" fill="#e2e8f0" font-size="11.5" font-weight="600">${DISP[m]}</text>
    </g>
  `).join("");
  document.getElementById("chart-iou").innerHTML = `<svg viewBox="0 0 ${W} ${H}">${gridSvg}${seriesSvg}${legend}</svg>`;
}

function renderProbeChart() {
  const m = DATA.modes[currentMode], pr = m.probes;
  const groups = [
    { key: "block_pos_r2_ro", label: "Block Pos ↑" },
    { key: "block_rot_r2_ro", label: "Block Rot ↑" },
    { key: "agent_r2_ro",     label: "Agent ↑" }
  ];
  if (currentMode === "static_tv") {
    groups.push({ key: "static_r2_lin",     label: "Wallpaper ↓" });
    groups.push({ key: "distractor_r2_mlp", label: "TV Leak ↓" });
  } else if (currentMode === "keypoints_tv") {
    groups.push({ key: "distractor_r2_mlp", label: "TV Leak ↓" });
    groups.push({ key: "rollout4_r2",       label: "4-Step Roll ↑" });
  } else if (currentMode === "semantic") {
    groups.push({ key: "distractor_r2_mlp", label: "Clutter ↓" });
  } else {
    groups.push({ key: "rollout4_r2",       label: "4-Step Roll ↑" });
  }

  const W = 540, H = 260, padL = 42, padR = 12, padT = 26, padB = 34;
  const pw = W - padL - padR, ph = H - padT - padB;
  const yOf = v => padT + (1 - Math.max(0, Math.min(1, v))) * ph;

  let svg = "";
  for (let i = 0; i <= 4; i++) {
    const gv = i * 0.25, gy = yOf(gv);
    svg += `<line x1="${padL}" y1="${gy}" x2="${W-padR}" y2="${gy}" stroke="#1e293b" stroke-width="1"/>`;
    svg += `<text x="${padL-7}" y="${gy+4}" fill="#94a3b8" font-size="11" text-anchor="end">${gv.toFixed(2)}</text>`;
  }
  const gw = pw / groups.length;
  const bw = Math.min(24, (gw - 16) / 3);
  groups.forEach((g, gi) => {
    const gx0 = padL + gi * gw + (gw - 3 * bw - 6) / 2;
    METHODS.forEach((mm, mi) => {
      const rawV = pr[mm][g.key] || 0;
      const val = Math.max(0, Math.min(1, rawV));
      const x = gx0 + mi * (bw + 3), y = yOf(val), h = Math.max(1, yOf(0) - y);
      svg += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="${COLORS[mm]}" opacity="${mm === 'PSReg' ? 0.96 : 0.78}"/>`;
      svg += `<text x="${(x + bw/2).toFixed(1)}" y="${(y - 4).toFixed(1)}" fill="#cbd5e1" font-size="9" text-anchor="middle">${val.toFixed(2)}</text>`;
    });
    svg += `<text x="${(padL + (gi + 0.5) * gw).toFixed(1)}" y="${H-10}" fill="#cbd5e1" font-size="10.5" text-anchor="middle">${g.label}</text>`;
  });
  const legend = METHODS.map((mm, i) => `
    <g transform="translate(${padL + 4 + i*98}, 4)">
      <rect x="0" y="2" width="10" height="10" rx="2" fill="${COLORS[mm]}"/>
      <text x="15" y="11" fill="#e2e8f0" font-size="11" font-weight="600">${DISP[mm]}</text>
    </g>
  `).join("");
  document.getElementById("chart-probes").innerHTML = `<svg viewBox="0 0 ${W} ${H}">${svg}${legend}</svg>`;
}

function renderFullTable() {
  const rows = [];
  MODES.forEach((mode, mi) => {
    const mData = DATA.modes[mode];
    const bestPeak = Math.max(...METHODS.map(k => mData.control[k].max_iou_mean));
    const bestFin = Math.max(...METHODS.map(k => mData.control[k].final_iou_mean));
    const bestRot = Math.max(...METHODS.map(k => mData.probes[k].block_rot_r2_ro));
    const bestRoll = Math.max(...METHODS.map(k => mData.probes[k].rollout4_r2));
    const bestErr = Math.min(...METHODS.map(k => mData.control[k].mean_pose_err_px));
    const bestDist = Math.min(...METHODS.map(k => mData.probes[k].distractor_r2_mlp));
    const bestStat = Math.min(...METHODS.map(k => mData.probes[k].static_r2_lin));

    METHODS.forEach((k, ki) => {
      const c = mData.control[k], p = mData.probes[k];
      const cls = (k === "PSReg" ? "row-psr " : "") + (mi > 0 && ki === 0 ? "mode-sep" : "");
      const hasD = mode !== "clean";
      const hasS = mode === "static_tv";
      rows.push(`
        <tr class="${cls}">
          <td><span class="dot ${k === 'SIGReg' ? 'sig' : k === 'VICReg' ? 'vic' : 'psr'}"></span><strong>${MODE_SHORT[mode]}</strong> / ${DISP[k]}</td>
          <td class="${c.max_iou_mean >= bestPeak - 0.002 ? 'best' : ''}">${pct(c.max_iou_mean)} &plusmn; ${pct(c.max_iou_std)}</td>
          <td class="${c.final_iou_mean >= bestFin - 0.002 ? 'best' : ''}">${pct(c.final_iou_mean)}</td>
          <td>${pct(c.success_70)}</td>
          <td class="${p.block_rot_r2_ro >= bestRot - 0.003 ? 'best' : (p.block_rot_r2_ro < 0.2 ? 'bad' : '')}">${f3(p.block_rot_r2_ro)}</td>
          <td class="${p.rollout4_r2 >= bestRoll - 0.01 ? 'best' : (p.rollout4_r2 < 0.2 ? 'bad' : '')}">${f3(p.rollout4_r2)}</td>
          <td class="${c.mean_pose_err_px <= bestErr + 0.1 ? 'best' : ''}">${c.mean_pose_err_px.toFixed(1)}px / ${c.mean_ang_err_deg.toFixed(1)}°</td>
          <td class="${hasS ? (p.static_r2_lin <= bestStat + 0.02 ? 'best' : (p.static_r2_lin > 0.4 ? 'bad' : '')) : ''}">${hasS ? f3(p.static_r2_lin) : '—'}</td>
          <td class="${hasD ? (p.distractor_r2_mlp <= bestDist + 0.02 ? 'best' : (p.distractor_r2_mlp > 0.3 ? 'bad' : '')) : ''}">${hasD ? f3(p.distractor_r2_mlp) : '—'}</td>
          <td>${p.eff_rank.toFixed(1)}</td>
        </tr>
      `);
    });
  });

  document.getElementById("full-table").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Regime / Method</th>
          <th>Peak IoU ↑</th>
          <th>Final IoU ↑</th>
          <th>Succ &ge;70% ↑</th>
          <th>Block Rot R&sup2; ↑</th>
          <th>4-Step Roll R&sup2; ↑</th>
          <th>Belief Err (Pos/Ang) ↓</th>
          <th>Wallpaper ↓</th>
          <th>TV / Clutter ↓</th>
          <th>Eff. Rank</th>
        </tr>
      </thead>
      <tbody>${rows.join("")}</tbody>
    </table>
  `;
}

document.getElementById("gpu-badge").textContent = DATA.device || "RTX 3080";
document.getElementById("cfg-footer").textContent =
  `${DATA.config.eval_episodes} eval eps × ${DATA.config.eval_steps} steps @ ${DATA.config.video_fps} FPS (${DATA.config.video_strip_res}) · ${DATA.config.total_videos || 64} H.264 MP4s`;
renderFullTable();
setMode("static_tv");
</script>
</body>
</html>
"""


def main() -> None:
    if not RESULTS_JSON.exists():
        raise FileNotFoundError(f"Run pusht_bench/train_and_eval.py first; missing {RESULTS_JSON}")
    results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    html = HTML_TEMPLATE.replace("__RESULTS_JSON__", json.dumps(results))
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"[OK] Built 4-regime PSReg v2 website at {OUT_HTML} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
