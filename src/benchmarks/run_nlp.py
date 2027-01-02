"""Tiny Transformer language-model benchmark with offline-safe corpus fallback."""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn as nn

from src.benchmarks.data import load_char_corpus
from src.benchmarks.models import TinyTransformerLM, count_params
from src.optimizers.baselines import DEFAULT_LR, LR_GRIDS, OPTIMIZER_NAMES, build_optimizer, optimizer_state_bytes
from src.utils.runtime import (
    configure_runtime,
    load_json,
    parse_seeds,
    repo_root,
    resume_existing,
    rss_bytes,
    safe_name,
    save_json,
    set_seed,
)


PROFILES = {
    "smoke": {"batch_size": 16, "seq_len": 32, "steps": 20, "eval_batches": 4, "search_steps": 12, "d_model": 32, "nlayers": 1},
    "cpu-laptop": {"batch_size": 32, "seq_len": 64, "steps": 250, "eval_batches": 20, "search_steps": 60, "d_model": 64, "nlayers": 2},
    "gpu-full": {"batch_size": 64, "seq_len": 128, "steps": 4000, "eval_batches": None, "search_steps": 200, "d_model": 256, "nlayers": 4},
}


@torch.no_grad()
def evaluate(model, loader, device, max_batches=None):
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total = 0.0
    n_tok = 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        n = y.numel()
        total += float(loss.item()) * n
        n_tok += int(n)
    mean_loss = total / max(n_tok, 1)
    ppl = math.exp(min(mean_loss, 20.0))
    return mean_loss, ppl, n_tok


def train_one(opt_name, seed, profile, lr, device, steps_override=None):
    set_seed(seed)
    cfg = PROFILES[profile]
    train_loader, val_loader, meta = load_char_corpus(cfg["seq_len"], cfg["batch_size"], seed, profile)
    nhead = 4 if cfg["d_model"] >= 64 else 2
    model = TinyTransformerLM(
        vocab_size=meta["vocab_size"],
        d_model=cfg["d_model"],
        nhead=nhead,
        nlayers=cfg["nlayers"],
        dim_ff=cfg["d_model"] * 2,
        max_len=cfg["seq_len"],
    ).to(device)
    opt = build_optimizer(opt_name, model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    steps_target = cfg["steps"] if steps_override is None else steps_override
    history = []
    rss0 = rss_bytes()
    t0 = time.perf_counter()
    step_times = []
    steps = 0
    tokens = 0
    train_iter = iter(train_loader)
    last_train = None
    while steps < steps_target:
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)
        t_step = time.perf_counter()
        x = x.to(device)
        y = y.to(device)
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        opt.step()
        steps += 1
        tokens += int(y.numel())
        last_train = float(loss.detach().cpu())
        step_times.append(time.perf_counter() - t_step)
        if steps == 1 or steps % 25 == 0 or steps == steps_target:
            history.append({"step": steps, "train_loss": last_train})
    val_loss, ppl, eval_n = evaluate(model, val_loader, device, cfg["eval_batches"])
    elapsed = time.perf_counter() - t0
    finite = bool(all(torch.isfinite(p).all() for p in model.parameters()))
    tok_per_sec = tokens / max(elapsed, 1e-12)
    return {
        "batch_size": cfg["batch_size"],
        "benchmark": "nlp",
        "cpu_tokens_per_sec": tok_per_sec if str(device) == "cpu" else None,
        "dataset_meta": meta,
        "device": str(device),
        "elapsed_sec": elapsed,
        "eval_n_tokens": eval_n,
        "final_val_loss": val_loss,
        "final_val_perplexity": ppl,
        "finite": finite,
        "gpu_tokens_per_sec": tok_per_sec if str(device) == "cuda" else None,
        "history": history,
        "lr": lr,
        "mean_step_time_sec": float(sum(step_times) / max(len(step_times), 1)),
        "n_params": count_params(model),
        "optimizer": opt_name,
        "optimizer_state_bytes": optimizer_state_bytes(opt),
        "profile": profile,
        "rss_delta_bytes": rss_bytes() - rss0,
        "seed": seed,
        "seq_len": cfg["seq_len"],
        "steps": steps,
        "task": "char_lm",
    }


def search_lr(profile, device):
    cfg = PROFILES[profile]
    payload = {"profile": profile, "task": "nlp", "results": []}
    selected = {}
    for name in OPTIMIZER_NAMES:
        trials = []
        best_lr = DEFAULT_LR[name]
        best_loss = float("inf")
        for lr in LR_GRIDS[name]:
            rec = train_one(name, 0, profile, float(lr), device, steps_override=cfg["search_steps"])
            trials.append({"lr": float(lr), "final_val_loss": rec["final_val_loss"]})
            if rec["final_val_loss"] < best_loss:
                best_loss = rec["final_val_loss"]
                best_lr = float(lr)
        payload["results"].append(
            {"optimizer": name, "grid": list(LR_GRIDS[name]), "trials": trials, "selected_lr": best_lr}
        )
        selected[name] = best_lr
        print(f"[nlp-lr] {name:14s} lr={best_lr} val_loss={best_loss:.4f}")
    return payload, selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="cpu-laptop", choices=list(PROFILES))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--search-lr", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-dir", default=str(repo_root() / "results" / "nlp"))
    args = parser.parse_args()

    info = configure_runtime()
    device = torch.device(info["device"])
    seeds = parse_seeds(args.seeds)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.search_lr:
        payload, selected = search_lr(args.profile, device)
        search_dir = repo_root() / "results" / "lr_search"
        save_json(search_dir / "nlp.json", payload)
        save_json(search_dir / "nlp_selected.json", selected)
        return

    selected = dict(DEFAULT_LR)
    sel_path = repo_root() / "results" / "lr_search" / "nlp_selected.json"
    if sel_path.exists():
        selected.update(load_json(sel_path))

    rows = []
    for name in OPTIMIZER_NAMES:
        for seed in seeds:
            out_path = out_dir / f"{safe_name(name)}__seed{seed}.json"
            rec = resume_existing(out_path, args.profile, args.resume)
            if rec is not None:
                rows.append(rec)
                print(
                    f"[nlp] skip {name:14s} seed={seed} ppl={rec['final_val_perplexity']:.3f}"
                )
                continue
            rec = train_one(name, seed, args.profile, float(selected[name]), device)
            save_json(out_path, rec)
            rows.append(rec)
            print(
                f"[nlp] {name:14s} seed={seed} ppl={rec['final_val_perplexity']:.3f} "
                f"t={rec['elapsed_sec']:.1f}s"
            )
    save_json(out_dir / "summary.json", rows)
    csv_path = out_dir / "summary.csv"
    keys = [
        "optimizer",
        "seed",
        "final_val_loss",
        "final_val_perplexity",
        "lr",
        "elapsed_sec",
        "mean_step_time_sec",
        "optimizer_state_bytes",
        "n_params",
        "profile",
        "cpu_tokens_per_sec",
        "gpu_tokens_per_sec",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
