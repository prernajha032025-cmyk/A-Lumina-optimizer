"""Ill-conditioned / noisy non-convex synthetic benchmarks."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch

from src.benchmarks.functions import (
    PROBLEMS,
    beale_2d,
    make_ill_quadratic,
    quadratic,
    rosenbrock,
)
from src.optimizers.baselines import DEFAULT_LR, LR_GRIDS, OPTIMIZER_NAMES, build_optimizer, optimizer_state_bytes
from src.utils.runtime import (
    configure_runtime,
    parse_seeds,
    repo_root,
    resume_existing,
    rss_bytes,
    save_json,
    safe_name,
    set_seed,
)


PROFILES = {
    "smoke": {"steps": 40, "problems": ("rosenbrock", "noisy_quadratic"), "search_steps": 20},
    "cpu-laptop": {
        "steps": 400,
        "problems": ("rosenbrock", "beale", "noisy_quadratic", "sparse_quadratic"),
        "search_steps": 80,
    },
    "gpu-full": {
        "steps": 2000,
        "problems": ("rosenbrock", "beale", "noisy_quadratic", "sparse_quadratic"),
        "search_steps": 200,
    },
}


def _objective(problem: str, x: torch.Tensor, extras: dict) -> torch.Tensor:
    if problem == "rosenbrock":
        return rosenbrock(x)
    if problem == "beale":
        return beale_2d(x)
    return quadratic(x, extras["matrix"])


def run_one(problem: str, opt_name: str, seed: int, steps: int, lr: float, device: torch.device, profile: str) -> dict:
    set_seed(seed)
    spec = PROBLEMS[problem]
    dim = int(spec["dim"])
    extras = {}
    if problem in {"noisy_quadratic", "sparse_quadratic"}:
        extras["matrix"] = make_ill_quadratic(dim, float(spec["cond"]), device, seed=11)
        x = torch.randn(dim, device=device)
    elif problem == "beale":
        x = torch.tensor([3.0, 0.5], device=device) + 0.05 * torch.randn(2, device=device)
    else:
        x = torch.full((dim,), -1.2, device=device) + 0.05 * torch.randn(dim, device=device)
        x[1::2] = 1.0
    x = torch.nn.Parameter(x)
    opt = build_optimizer(opt_name, [x], lr=lr)
    history = []
    rss0 = rss_bytes()
    t0 = time.perf_counter()
    step_times = []
    noise_std = float(spec.get("noise_std", 0.0))
    sparsity = float(spec.get("sparsity", 0.0))
    last_loss = None
    for step in range(1, steps + 1):
        t_step = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = _objective(problem, x, extras)
        if noise_std > 0:
            noisy = loss + noise_std * torch.randn((), device=device)
            noisy.backward()
        else:
            loss.backward()
        if sparsity > 0 and x.grad is not None:
            mask = (torch.rand_like(x.grad) > sparsity).to(dtype=x.grad.dtype)
            x.grad.mul_(mask)
        opt.step()
        step_times.append(time.perf_counter() - t_step)
        last_loss = float(loss.detach().cpu())
        if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
            history.append({"step": step, "loss": last_loss})
    elapsed = time.perf_counter() - t0
    finite = bool(torch.isfinite(x).all() and last_loss is not None and torch.isfinite(torch.tensor(last_loss)))
    return {
        "benchmark": "synthetic",
        "device": str(device),
        "dim": dim,
        "elapsed_sec": elapsed,
        "final_loss": last_loss,
        "finite": finite,
        "history": history,
        "lr": lr,
        "mean_step_time_sec": float(sum(step_times) / max(len(step_times), 1)),
        "noise_std": noise_std,
        "optimizer": opt_name,
        "optimizer_state_bytes": optimizer_state_bytes(opt),
        "problem": problem,
        "profile": profile,
        "rss_delta_bytes": rss_bytes() - rss0,
        "seed": seed,
        "sparsity": sparsity,
        "steps": steps,
    }


def search_lr(problem: str, opt_name: str, steps: int, device: torch.device) -> dict:
    grid = LR_GRIDS[opt_name]
    trials = []
    best = None
    for lr in grid:
        rec = run_one(problem, opt_name, seed=0, steps=steps, lr=float(lr), device=device, profile="lr-search")
        trials.append({"lr": float(lr), "final_loss": rec["final_loss"], "finite": rec["finite"]})
        score = rec["final_loss"] if rec["finite"] else float("inf")
        if best is None or score < best["final_loss"]:
            best = {"lr": float(lr), "final_loss": score}
    return {"optimizer": opt_name, "problem": problem, "grid": list(grid), "trials": trials, "selected_lr": best["lr"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="cpu-laptop", choices=list(PROFILES))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--search-lr", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-dir", default=str(repo_root() / "results" / "synthetic"))
    args = parser.parse_args()

    info = configure_runtime()
    device = torch.device(info["device"])
    cfg = PROFILES[args.profile]
    seeds = parse_seeds(args.seeds)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = {name: DEFAULT_LR[name] for name in OPTIMIZER_NAMES}

    if args.search_lr:
        search_dir = repo_root() / "results" / "lr_search"
        search_dir.mkdir(parents=True, exist_ok=True)
        search_payload = {"profile": args.profile, "task": "synthetic", "results": []}
        # Use Rosenbrock as the synthetic selection problem; equal grid cardinality.
        for name in OPTIMIZER_NAMES:
            rec = search_lr("rosenbrock", name, cfg["search_steps"], device)
            search_payload["results"].append(rec)
            selected[name] = rec["selected_lr"]
            print(f"[synthetic-lr] {name:14s} lr={rec['selected_lr']}")
        save_json(search_dir / "synthetic.json", search_payload)
        save_json(search_dir / "synthetic_selected.json", selected)
        return

    sel_path = repo_root() / "results" / "lr_search" / "synthetic_selected.json"
    if sel_path.exists() and not args.search_lr:
        from src.utils.runtime import load_json

        selected.update(load_json(sel_path))

    rows = []
    for problem in cfg["problems"]:
        for name in OPTIMIZER_NAMES:
            for seed in seeds:
                fname = f"{problem}__{safe_name(name)}__seed{seed}.json"
                rec = resume_existing(out_dir / fname, args.profile, args.resume)
                if rec is not None:
                    rows.append(rec)
                    print(
                        f"[synthetic] skip {problem:18s} {name:14s} seed={seed} "
                        f"loss={rec['final_loss']}"
                    )
                    continue
                rec = run_one(
                    problem,
                    name,
                    seed,
                    cfg["steps"],
                    float(selected[name]),
                    device,
                    args.profile,
                )
                save_json(out_dir / fname, rec)
                rows.append(rec)
                print(
                    f"[synthetic] {problem:18s} {name:14s} seed={seed} "
                    f"loss={rec['final_loss']:.6g} t={rec['elapsed_sec']:.2f}s"
                )

    save_json(out_dir / "summary.json", rows)
    csv_path = out_dir / "summary.csv"
    keys = [
        "problem",
        "optimizer",
        "seed",
        "final_loss",
        "lr",
        "elapsed_sec",
        "mean_step_time_sec",
        "optimizer_state_bytes",
        "profile",
        "finite",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
