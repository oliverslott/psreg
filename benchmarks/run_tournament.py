"""CLI tournament runner for Predictable-Spread Regularization benchmarks.

Runs baselines (`PureJEPA`, `VICReg`, `SIGReg`) and any auto-discovered
`CANDIDATES` from `proposals/*.py` across all 6 adversarial stress-test suites
on GPU, writing clean JSON + Markdown leaderboards to `benchmarks/results/`.

Examples:
    python -m benchmarks.run_tournament --baselines-only --tag baselines
    python -m benchmarks.run_tournament --seeds 2 --tag tournament
    python -m benchmarks.run_tournament --methods PureJEPA,SIGReg --tasks noisy_tv,visual_world
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch

from .baselines import BASELINES
from .interface import ObjectiveFactory, validate_objective
from .tasks import (
    build_noisy_tv_data,
    build_rank1_trap_data,
    build_static_trap_data,
    build_visual_world_data,
    run_collapse_scale,
    run_noisy_tv,
    run_rank1_trap,
    run_scaling,
    run_static_trap,
    run_visual_world,
)

ALL_TASKS = (
    "noisy_tv",
    "rank1_trap",
    "static_trap",
    "static_trap_act",
    "collapse_scale",
    "visual_world",
    "scaling",
)


def discover_proposals(
    proposals_dir: Path,
    only_stems: set[str] | None = None,
) -> dict[str, ObjectiveFactory]:
    """Load all `CANDIDATES` dicts from top-level `proposals/*.py` files."""
    found: dict[str, ObjectiveFactory] = {}
    if not proposals_dir.exists():
        return found

    root_str = str(proposals_dir.parent.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    for py_file in sorted(proposals_dir.glob("*.py")):
        if py_file.name.startswith("_"):
            continue
        if only_stems is not None and py_file.stem not in only_stems:
            continue
        mod_name = f"proposals.{py_file.stem}"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, py_file)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            cands = getattr(mod, "CANDIDATES", None)
            if isinstance(cands, dict):
                for cname, factory in cands.items():
                    key = cname if cname not in found else f"{py_file.stem}:{cname}"
                    found[key] = factory
                    print(f"[discover] Loaded candidate `{key}` from {py_file.name}")
        except Exception as exc:
            print(f"[discover][WARN] Failed loading {py_file.name}: {type(exc).__name__}: {exc}")
    return found


def _aggregate_seed_dicts(seed_results: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Aggregate list of per-seed metric dicts into {metric: {mean, std}}."""
    keys: list[str] = []
    for d in seed_results:
        for k in d:
            if k not in keys:
                keys.append(k)

    agg: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [float(d[k]) for d in seed_results if k in d and math.isfinite(float(d[k]))]
        if not vals:
            agg[k] = {"mean": float("nan"), "std": float("nan")}
        elif len(vals) == 1:
            agg[k] = {"mean": vals[0], "std": 0.0}
        else:
            agg[k] = {"mean": statistics.mean(vals), "std": statistics.stdev(vals)}
    return agg


def _fmt(agg: dict[str, dict[str, float]], key: str, digits: int = 3, show_std: bool = False) -> str:
    if key not in agg:
        return "-"
    m = agg[key]["mean"]
    s = agg[key]["std"]
    if not math.isfinite(m):
        return "NaN"
    if show_std and s > 0:
        return f"{m:.{digits}f}±{s:.{digits}f}"
    return f"{m:.{digits}f}"


def _build_markdown_report(
    results: dict[str, Any],
    methods: list[str],
    tasks: list[str],
    seeds: list[int],
    device_name: str,
    elapsed_sec: float,
) -> str:
    show_std = len(seeds) > 1
    lines: list[str] = [
        "# Predictable-Spread Regularization Benchmark Leaderboard",
        "",
        f"- **Device**: `{device_name}`",
        f"- **Seeds**: `{seeds}`",
        f"- **Tasks**: `{', '.join(tasks)}`",
        f"- **Total Wall Time**: `{elapsed_sec:.1f}s`",
        f"- **Mode**: Symmetric Online JEPA (NO EMA target encoder; EMA compatibility checked in Task 4C)",
        "",
    ]

    # Executive summary table across key axes
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(
        "| Method | T1 `sig_r2` ↑ | T1 `noi_r2` ↓ | T1 `sel` ↑ | T2 `hard_r2` ↑ | T2 `sig_rank` ↑ | "
        "T3 `dyn_r2` ↑ | T3 `sta_r2` ↓ | T3a `dyn_r2` ↑ | T4 `esc_r2` ↑ | T4 `norm_rat` ≈1 | "
        "T5 `ball_r2` ↑ | T5 `tv_r2` ↓ | T6 `D4096 ms` ↓ |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in methods:
        r = results[m]
        t1 = r.get("noisy_tv", {}).get("agg", {})
        t2 = r.get("rank1_trap", {}).get("agg", {})
        t3 = r.get("static_trap", {}).get("agg", {})
        t3a = r.get("static_trap_act", {}).get("agg", {})
        t4 = r.get("collapse_scale", {}).get("agg", {})
        t5 = r.get("visual_world", {}).get("agg", {})
        t6 = r.get("scaling", {}).get("agg", {})
        lines.append(
            f"| `{m}` "
            f"| {_fmt(t1, 'signal_r2')} "
            f"| {_fmt(t1, 'noise_r2')} "
            f"| {_fmt(t1, 'signal_to_noise_selectivity')} "
            f"| {_fmt(t2, 'hard_signal_r2')} "
            f"| {_fmt(t2, 'signal_eff_rank', 2)} "
            f"| {_fmt(t3, 'dynamic_r2')} "
            f"| {_fmt(t3, 'static_r2')} "
            f"| {_fmt(t3a, 'dynamic_r2')} "
            f"| {_fmt(t4, 'escape_signal_r2')} "
            f"| {_fmt(t4, 'norm_ratio', 2)} "
            f"| {_fmt(t5, 'ball_avg_r2')} "
            f"| {_fmt(t5, 'tv_static_r2')} "
            f"| {_fmt(t6, 'D4096_ms', 2)} |"
        )
    lines.append("")

    # Per-task detailed tables
    if "noisy_tv" in tasks:
        lines += [
            "## Task 1 — Noisy-TV Nonlinear World (`noisy_tv`)",
            "Target: `signal_r2 -> 1.0`, `noise_r2 -> 0.0`, high `signal_to_noise_selectivity`.",
            "",
            "| Method | `signal_r2` (MLP) ↑ | `signal_r2_lin` ↑ | `noise_r2` (MLP) ↓ | `noise_r2_lin` ↓ | `selectivity` ↑ | `eff_rank` | `z_std` | `pred_r2` | `nan` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m in methods:
            a = results[m].get("noisy_tv", {}).get("agg", {})
            lines.append(
                f"| `{m}` | {_fmt(a,'signal_r2',3,show_std)} | {_fmt(a,'signal_r2_lin',3,show_std)} "
                f"| {_fmt(a,'noise_r2',3,show_std)} | {_fmt(a,'noise_r2_lin',3,show_std)} "
                f"| {_fmt(a,'signal_to_noise_selectivity',3,show_std)} | {_fmt(a,'eff_rank',2,show_std)} "
                f"| {_fmt(a,'z_std',3)} | {_fmt(a,'pred_r2',3,show_std)} | {_fmt(a,'nan_steps',0)} |"
            )
        lines.append("")

    if "rank1_trap" in tasks:
        lines += [
            "## Task 2 — Rank-1 / Easy-Clock Collapse Trap (`rank1_trap`)",
            "Target: recover 8D `hard_signal_r2` & `signal_eff_rank -> 8`, NOT just `easy_clock_r2`, with low `noise_r2`.",
            "",
            "| Method | `hard_signal_r2` (MLP) ↑ | `hard_lin` ↑ | `easy_clock_r2` | `noise_r2` ↓ | `signal_eff_rank` ↑ | `rec_dims` (/8) ↑ | `eff_rank` | `pred_r2` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m in methods:
            a = results[m].get("rank1_trap", {}).get("agg", {})
            lines.append(
                f"| `{m}` | {_fmt(a,'hard_signal_r2',3,show_std)} | {_fmt(a,'hard_signal_r2_lin',3,show_std)} "
                f"| {_fmt(a,'easy_clock_r2',3,show_std)} | {_fmt(a,'noise_r2',3,show_std)} "
                f"| {_fmt(a,'signal_eff_rank',2,show_std)} | {_fmt(a,'recovered_hard_dims',2,show_std)} "
                f"| {_fmt(a,'eff_rank',2,show_std)} | {_fmt(a,'pred_r2',3,show_std)} |"
            )
        lines.append("")

    for tname, title in (
        ("static_trap", "Task 3A — Static-Identity Copy-Paste Trap, Action-Free (`static_trap`)"),
        ("static_trap_act", "Task 3B — Static-Identity Copy-Paste Trap, Action-Conditioned (`static_trap_act`)"),
    ):
        if tname in tasks:
            lines += [
                f"## {title}",
                "Target: high `dynamic_r2`, low `noise_r2`, high `dynamic_vs_static_ratio` (latent capacity D=12 < 8 dyn + 8 static).",
                "",
                "| Method | `dynamic_r2` (MLP) ↑ | `dyn_lin` ↑ | `static_r2` (MLP) ↓ | `sta_lin` ↓ | `noise_r2` ↓ | `dyn/sta ratio` ↑ | `dyn-sta` ↑ | `eff_rank` |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for m in methods:
                a = results[m].get(tname, {}).get("agg", {})
                lines.append(
                    f"| `{m}` | {_fmt(a,'dynamic_r2',3,show_std)} | {_fmt(a,'dynamic_r2_lin',3,show_std)} "
                    f"| {_fmt(a,'static_r2',3,show_std)} | {_fmt(a,'static_r2_lin',3,show_std)} "
                    f"| {_fmt(a,'noise_r2',3,show_std)} | {_fmt(a,'dynamic_vs_static_ratio',2,show_std)} "
                    f"| {_fmt(a,'dynamic_minus_static',3,show_std)} | {_fmt(a,'eff_rank',2,show_std)} |"
                )
            lines.append("")

    if "collapse_scale" in tasks:
        lines += [
            "## Task 4 — Early-Collapse Escape, Scale Stability & EMA Compatibility (`collapse_scale`)",
            "Subtest A: 1e-4 head init. Subtest B: 1500 steps, no WD, no output LN. Subtest C: EMA target encoder (stop_grad).",
            "",
            "| Method | A:`esc_sig_r2` ↑ | A:`esc_noi_r2` ↓ | A:`init_grad` | A:`nan` | B:`norm_ratio` ≈1 | B:`max_norm` | B:`scale_sig_r2` ↑ | C:`ema_sig_r2` ↑ | C:`ema_noi_r2` ↓ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m in methods:
            a = results[m].get("collapse_scale", {}).get("agg", {})
            lines.append(
                f"| `{m}` | {_fmt(a,'escape_signal_r2',3,show_std)} | {_fmt(a,'escape_noise_r2',3,show_std)} "
                f"| {_fmt(a,'escape_initial_grad_norm',3)} | {_fmt(a,'escape_nan_steps',0)} "
                f"| {_fmt(a,'norm_ratio',2,show_std)} | {_fmt(a,'max_norm',2,show_std)} "
                f"| {_fmt(a,'scale_signal_r2',3,show_std)} "
                f"| {_fmt(a,'ema_signal_r2',3,show_std)} | {_fmt(a,'ema_noise_r2',3,show_std)} |"
            )
        lines.append("")

    if "visual_world" in tasks:
        lines += [
            "## Task 5 — Visual Pixel World: Moving Balls + Static Wallpaper + TV Static (`visual_world`)",
            "32x32x3 GPU-rendered frames, ConvNet encoder + MLP predictor. Target: high `ball_pos_r2` & `ball_vel_r2`, `tv_static_r2 -> 0.0`.",
            "",
            "| Method | `ball_pos_r2` ↑ | `pos_lin` ↑ | `ball_vel_r2` ↑ | `vel_lin` ↑ | `tv_static_r2` ↓ | `tv_lin` ↓ | `bg_id_r2` | `ball-tv` ↑ | `eff_rank` | `z_std` | `pred_r2` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m in methods:
            a = results[m].get("visual_world", {}).get("agg", {})
            lines.append(
                f"| `{m}` | {_fmt(a,'ball_pos_r2',3,show_std)} | {_fmt(a,'ball_pos_r2_lin',3,show_std)} "
                f"| {_fmt(a,'ball_vel_r2',3,show_std)} | {_fmt(a,'ball_vel_r2_lin',3,show_std)} "
                f"| {_fmt(a,'tv_static_r2',3,show_std)} | {_fmt(a,'tv_static_r2_lin',3,show_std)} "
                f"| {_fmt(a,'bg_id_r2',3,show_std)} | {_fmt(a,'ball_minus_tv',3,show_std)} "
                f"| {_fmt(a,'eff_rank',2,show_std)} | {_fmt(a,'z_std',3)} | {_fmt(a,'pred_r2',3,show_std)} |"
            )
        lines.append("")

    if "scaling" in tasks:
        lines += [
            "## Task 6 — High-Dim Scaling & Numerical Stability (`scaling`, B=128)",
            "",
            "| Method | D64 ms | D256 ms | D1024 ms | D4096 ms | D4096 MB | D64 NaN% | D4096 NaN% |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m in methods:
            a = results[m].get("scaling", {}).get("agg", {})
            lines.append(
                f"| `{m}` | {_fmt(a,'D64_ms',2)} | {_fmt(a,'D256_ms',2)} | {_fmt(a,'D1024_ms',2)} "
                f"| {_fmt(a,'D4096_ms',2)} | {_fmt(a,'D4096_peak_mb',1)} "
                f"| {_fmt(a,'D64_nan_rate',2)} | {_fmt(a,'D4096_nan_rate',2)} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="Run Predictable-Spread JEPA benchmark tournament.")
    parser.add_argument("--baselines-only", action="store_true", help="Only run built-in baselines.")
    parser.add_argument("--proposals-dir", type=Path, default=Path(__file__).resolve().parent.parent / "proposals")
    parser.add_argument("--proposal-files", type=str, default="", help="Optional comma-separated proposal file stems (e.g. 01_sketched,03_infotheory).")
    parser.add_argument("--methods", type=str, default="", help="Comma-separated subset of methods to run.")
    parser.add_argument("--tasks", type=str, default=",".join(ALL_TASKS), help="Comma-separated subset of tasks.")
    parser.add_argument("--seeds", type=int, default=1, help="Number of random seeds (0..seeds-1).")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--tag", type=str, default="tournament", help="Output filename prefix.")
    args = parser.parse_args()

    device = torch.device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"=== Predictable-Spread Benchmark Runner | Device: {device_name} ===")

    registry: dict[str, ObjectiveFactory] = dict(BASELINES)
    if not args.baselines_only:
        only_stems = (
            {s.strip() for s in args.proposal_files.split(",") if s.strip()}
            if args.proposal_files.strip()
            else None
        )
        registry.update(discover_proposals(args.proposals_dir, only_stems=only_stems))

    if args.methods.strip():
        requested = [m.strip() for m in args.methods.split(",") if m.strip()]
        registry = {k: v for k, v in registry.items() if k in requested}

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for t in tasks:
        if t not in ALL_TASKS:
            raise ValueError(f"Unknown task `{t}`. Choose from {ALL_TASKS}")

    seeds = list(range(args.seeds))

    # Validate every candidate objective before running
    valid_registry: dict[str, ObjectiveFactory] = {}
    for name, factory in registry.items():
        ok, msg = validate_objective(factory, device=device)
        if ok:
            valid_registry[name] = factory
            print(f"[validate] {name}: PASS")
        else:
            print(f"[validate] {name}: FAIL ({msg}) — skipping!")

    methods = list(valid_registry.keys())
    if not methods:
        print("No valid methods to run.")
        return

    # Pre-build datasets once per seed for exact apples-to-apples comparisons
    t_global = time.perf_counter()
    results: dict[str, dict[str, Any]] = {m: {} for m in methods}

    for task in tasks:
        print(f"\n--- Running Task: {task} ---")
        if task == "scaling":
            for m in methods:
                t0 = time.perf_counter()
                sc = run_scaling(valid_registry[m], device=device, seed=0)
                results[m][task] = {"seeds": [sc], "agg": _aggregate_seed_dicts([sc])}
                print(
                    f"  [{task}] {m:24s} | D64={sc['D64_ms']:.2f}ms D1024={sc['D1024_ms']:.2f}ms "
                    f"D4096={sc['D4096_ms']:.2f}ms ({sc['D4096_peak_mb']:.1f}MB, nan={sc['D4096_nan_rate']:.2f}) "
                    f"[{time.perf_counter() - t0:.1f}s]"
                )
            continue

        # Build shared datasets per seed
        seed_datasets: dict[int, Any] = {}
        for s in seeds:
            if task == "noisy_tv":
                seed_datasets[s] = build_noisy_tv_data(device=device, seed=100 + s)
            elif task == "rank1_trap":
                seed_datasets[s] = build_rank1_trap_data(device=device, seed=200 + s)
            elif task == "static_trap":
                seed_datasets[s] = build_static_trap_data(device=device, action_conditioned=False, seed=300 + s)
            elif task == "static_trap_act":
                seed_datasets[s] = build_static_trap_data(device=device, action_conditioned=True, seed=350 + s)
            elif task == "collapse_scale":
                seed_datasets[s] = build_noisy_tv_data(device=device, seed=400 + s)
            elif task == "visual_world":
                seed_datasets[s] = build_visual_world_data(device=device, seed=500 + s)

        for m in methods:
            per_seed: list[dict[str, float]] = []
            t0 = time.perf_counter()
            for s in seeds:
                factory = valid_registry[m]
                if task == "noisy_tv":
                    res = run_noisy_tv(factory, device=device, seed=s, data=seed_datasets[s])
                elif task == "rank1_trap":
                    res = run_rank1_trap(factory, device=device, seed=s, data=seed_datasets[s])
                elif task == "static_trap":
                    res = run_static_trap(factory, device=device, action_conditioned=False, seed=s, data=seed_datasets[s])
                elif task == "static_trap_act":
                    res = run_static_trap(factory, device=device, action_conditioned=True, seed=s, data=seed_datasets[s])
                elif task == "collapse_scale":
                    res = run_collapse_scale(factory, device=device, seed=s, data=seed_datasets[s])
                elif task == "visual_world":
                    res = run_visual_world(factory, device=device, seed=s, data=seed_datasets[s])
                else:
                    raise RuntimeError(task)
                per_seed.append(res)

            agg = _aggregate_seed_dicts(per_seed)
            results[m][task] = {"seeds": per_seed, "agg": agg}
            dt = time.perf_counter() - t0

            # Concise live summary line
            if task == "noisy_tv":
                summary = (
                    f"sig={agg['signal_r2']['mean']:.3f} (lin={agg['signal_r2_lin']['mean']:.3f}) "
                    f"noi={agg['noise_r2']['mean']:.3f} (lin={agg['noise_r2_lin']['mean']:.3f}) "
                    f"sel={agg['signal_to_noise_selectivity']['mean']:.3f} rank={agg['eff_rank']['mean']:.1f}"
                )
            elif task == "rank1_trap":
                summary = (
                    f"hard={agg['hard_signal_r2']['mean']:.3f} clock={agg['easy_clock_r2']['mean']:.3f} "
                    f"noi={agg['noise_r2']['mean']:.3f} sig_rank={agg['signal_eff_rank']['mean']:.2f}"
                )
            elif task in ("static_trap", "static_trap_act"):
                summary = (
                    f"dyn={agg['dynamic_r2']['mean']:.3f} sta={agg['static_r2']['mean']:.3f} "
                    f"noi={agg['noise_r2']['mean']:.3f} ratio={agg['dynamic_vs_static_ratio']['mean']:.2f}"
                )
            elif task == "collapse_scale":
                summary = (
                    f"esc_sig={agg['escape_signal_r2']['mean']:.3f} norm_rat={agg['norm_ratio']['mean']:.2f} "
                    f"max_n={agg['max_norm']['mean']:.1f} ema_sig={agg['ema_signal_r2']['mean']:.3f}"
                )
            elif task == "visual_world":
                summary = (
                    f"pos={agg['ball_pos_r2']['mean']:.3f} vel={agg['ball_vel_r2']['mean']:.3f} "
                    f"tv={agg['tv_static_r2']['mean']:.3f} bg={agg['bg_id_r2']['mean']:.3f} "
                    f"rank={agg['eff_rank']['mean']:.1f} std={agg['z_std']['mean']:.3f} pred={agg['pred_r2']['mean']:.3f}"
                )
            else:
                summary = ""
            print(f"  [{task}] {m:24s} | {summary} [{dt:.1f}s]")

        # Save incremental checkpoint after each task completes
        args.out_dir.mkdir(parents=True, exist_ok=True)
        elapsed_so_far = time.perf_counter() - t_global
        done_tasks = tasks[: tasks.index(task) + 1]
        ckpt_payload = {
            "meta": {
                "device": device_name,
                "seeds": seeds,
                "tasks": done_tasks,
                "methods": methods,
                "elapsed_sec": elapsed_so_far,
            },
            "results": results,
        }
        (args.out_dir / f"{args.tag}.json").write_text(json.dumps(ckpt_payload, indent=2), encoding="utf-8")
        (args.out_dir / f"{args.tag}.md").write_text(
            _build_markdown_report(results, methods, done_tasks, seeds, device_name, elapsed_so_far),
            encoding="utf-8",
        )

    elapsed_sec = time.perf_counter() - t_global
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / f"{args.tag}.json"
    md_path = args.out_dir / f"{args.tag}.md"

    payload = {
        "meta": {
            "device": device_name,
            "seeds": seeds,
            "tasks": tasks,
            "methods": methods,
            "elapsed_sec": elapsed_sec,
        },
        "results": results,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_report = _build_markdown_report(results, methods, tasks, seeds, device_name, elapsed_sec)
    md_path.write_text(md_report, encoding="utf-8")

    print(f"\n=== Saved results to:\n  JSON: {json_path}\n  MD:   {md_path}\n  Total: {elapsed_sec:.1f}s ===")


if __name__ == "__main__":
    main()
