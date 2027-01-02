"""Learning-rate and beta sensitivity grids under equal tuning budgets."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from src.benchmarks.run_synthetic import run_one as run_synthetic_one
from src.benchmarks.run_vision import train_one as train_vision_one
from src.optimizers.baselines import LR_GRIDS, build_optimizer
from src.utils.runtime import (
    configure_runtime,
    parse_seeds,
    repo_root,
    resume_existing,
    safe_name,
    save_json,
    set_seed,
)


SENS_OPTS = ("A-Lumina", "AdamW", "C-AdamW", "Lion", "C-Lion")
BETAS = (0.9, 0.99)

# Equal-cardinality grids: three learning rates per optimizer family.
SENS_LR = {
    "A-Lumina": (3e-4, 1e-3, 3e-3, 1e-2),
    "AdamW": (3e-4, 1e-3, 3e-3, 1e-2),
    "C-AdamW": (3e-4, 1e-3, 3e-3, 1e-2),
    "Lion": (1e-4, 3e-4, 1e-3, 3e-3),
    "C-Lion": (1e-4, 3e-4, 1e-3, 3e-3),
}


def _fmt_lr(lr: float) -> str:
    return f"{lr:.0e}".replace("e-0", "e-").replace("e+0", "e+")


def run_vision_cell(opt_name, lr, beta, seed, profile, device):
    # train_one uses default beta=0.9 inside build_optimizer; rebuild locally.
    from src.benchmarks.data import load_vision
    from src.benchmarks.models import SmallCNN, ResNet8, count_params
    from src.benchmarks.run_vision import PROFILES, evaluate
    from src.optimizers.baselines import optimizer_state_bytes
    import time
    import torch.nn as nn
    from src.utils.runtime import rss_bytes

    set_seed(seed)
    cfg = PROFILES[profile]
    train_loader, test_loader, meta = load_vision(profile, cfg["batch_size"], seed)
    if profile == "gpu-full":
        model = ResNet8(num_classes=meta["num_classes"]).to(device)
    else:
        model = SmallCNN(in_ch=meta["in_ch"], num_classes=meta["num_classes"]).to(device)
    opt = build_optimizer(opt_name, model.parameters(), lr=lr, beta=beta)
    loss_fn = nn.CrossEntropyLoss()
    max_batches = 8 if profile == "smoke" else (24 if profile == "cpu-laptop" else cfg["max_batches"])
    epochs = 1 if profile != "gpu-full" else 2
    steps = 0
    t0 = time.perf_counter()
    rss0 = rss_bytes()
    for epoch in range(epochs):
        model.train()
        for b_idx, (x, y) in enumerate(train_loader):
            if max_batches is not None and b_idx >= max_batches:
                break
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            steps += 1
    test_loss, test_acc, eval_n = evaluate(model, test_loader, device, cfg["eval_batches"])
    return {
        "benchmark": "sensitivity-vision",
        "beta": beta,
        "device": str(device),
        "elapsed_sec": time.perf_counter() - t0,
        "eval_n": eval_n,
        "final_test_accuracy": test_acc,
        "final_test_loss": test_loss,
        "lr": lr,
        "n_params": count_params(model),
        "optimizer": opt_name,
        "optimizer_state_bytes": optimizer_state_bytes(opt),
        "profile": profile,
        "rss_delta_bytes": rss_bytes() - rss0,
        "seed": seed,
        "steps": steps,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="cpu-laptop", choices=["smoke", "cpu-laptop", "gpu-full"])
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-dir", default=str(repo_root() / "results" / "sensitivity"))
    args = parser.parse_args()

    info = configure_runtime()
    device = torch.device(info["device"])
    seeds = parse_seeds(args.seeds)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Smoke / cpu-laptop use a reduced grid to keep wall-clock bounded while
    # preserving equal cardinality across the five compared optimizers.
    rows = []
    syn_steps = 40 if args.profile == "smoke" else (120 if args.profile == "cpu-laptop" else 400)
    for name in SENS_OPTS:
        lrs = SENS_LR[name][:2] if args.profile == "smoke" else SENS_LR[name]
        betas = BETAS[:1] if args.profile == "smoke" else BETAS
        for lr in lrs:
            for beta in betas:
                for seed in seeds:
                    fname = f"{safe_name(name)}__lr{_fmt_lr(lr)}__beta{beta:.2f}__seed{seed}.json"
                    rec = resume_existing(out_dir / fname, args.profile, args.resume)
                    if rec is not None:
                        rows.append(rec)
                        print(
                            f"[sens] skip {name:10s} lr={lr:.1e} beta={beta:.2f} seed={seed} "
                            f"loss={rec['final_loss']} acc={rec['final_test_accuracy']:.4f}"
                        )
                        continue
                    syn = run_synthetic_one(
                        "rosenbrock",
                        name,
                        seed,
                        syn_steps,
                        float(lr),
                        device,
                        args.profile,
                    )
                    # Override beta by rerunning with a custom optimizer when needed.
                    syn = _synthetic_with_beta(name, seed, syn_steps, float(lr), float(beta), device, args.profile)
                    vis = run_vision_cell(name, float(lr), float(beta), seed, args.profile, device)
                    rec = {
                        "beta": float(beta),
                        "final_loss": syn["final_loss"],
                        "final_test_accuracy": vis["final_test_accuracy"],
                        "lr": float(lr),
                        "optimizer": name,
                        "profile": args.profile,
                        "seed": seed,
                        "synthetic": syn,
                        "vision": vis,
                    }
                    save_json(out_dir / fname, rec)
                    rows.append(rec)
                    print(
                        f"[sens] {name:10s} lr={lr:.1e} beta={beta:.2f} seed={seed} "
                        f"loss={syn['final_loss']:.4g} acc={vis['final_test_accuracy']:.4f}"
                    )

    save_json(out_dir / "summary.json", rows)
    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["optimizer", "lr", "beta", "seed", "final_loss", "final_test_accuracy", "profile"],
        )
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in w.fieldnames})
    print(f"Wrote {csv_path}")


def _synthetic_with_beta(name, seed, steps, lr, beta, device, profile):
    from src.benchmarks.functions import rosenbrock
    from src.optimizers.baselines import optimizer_state_bytes
    from src.utils.runtime import rss_bytes
    import time

    set_seed(seed)
    dim = 20
    x = torch.full((dim,), -1.2, device=device) + 0.05 * torch.randn(dim, device=device)
    x[1::2] = 1.0
    x = torch.nn.Parameter(x)
    opt = build_optimizer(name, [x], lr=lr, beta=beta)
    t0 = time.perf_counter()
    rss0 = rss_bytes()
    last = None
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = rosenbrock(x)
        loss.backward()
        opt.step()
        last = float(loss.detach().cpu())
    return {
        "benchmark": "sensitivity-synthetic",
        "beta": beta,
        "device": str(device),
        "elapsed_sec": time.perf_counter() - t0,
        "final_loss": last,
        "lr": lr,
        "optimizer": name,
        "optimizer_state_bytes": optimizer_state_bytes(opt),
        "problem": "rosenbrock",
        "profile": profile,
        "rss_delta_bytes": rss_bytes() - rss0,
        "seed": seed,
        "steps": steps,
        "finite": bool(torch.isfinite(x).all()),
    }


if __name__ == "__main__":
    main()
