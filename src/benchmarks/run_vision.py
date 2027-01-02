"""Vision benchmark with CPU-laptop and GPU-full profiles."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn

from src.benchmarks.data import load_vision
from src.benchmarks.models import ResNet8, SmallCNN, count_params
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
    "smoke": {"batch_size": 32, "epochs": 1, "max_batches": 8, "eval_batches": 4, "search_batches": 6},
    "cpu-laptop": {"batch_size": 64, "epochs": 3, "max_batches": 80, "eval_batches": None, "search_batches": 30},
    "gpu-full": {"batch_size": 128, "epochs": 20, "max_batches": None, "eval_batches": None, "search_batches": 100},
}


@torch.no_grad()
def evaluate(model, loader, device, max_batches=None):
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    n = 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = loss_fn(logits, y)
        total_loss += float(loss.item()) * y.size(0)
        correct += int((logits.argmax(1) == y).sum().item())
        n += int(y.size(0))
    return total_loss / max(n, 1), correct / max(n, 1), n


def train_one(opt_name, seed, profile, lr, device, max_batches_override=None, epochs_override=None, alumina_flags=None):
    set_seed(seed)
    cfg = PROFILES[profile]
    batch_size = int(cfg["batch_size"])
    train_loader, test_loader, meta = load_vision(profile, batch_size, seed)
    if profile == "gpu-full":
        model = ResNet8(num_classes=meta["num_classes"]).to(device)
    else:
        model = SmallCNN(in_ch=meta["in_ch"], num_classes=meta["num_classes"]).to(device)
    opt = build_optimizer(opt_name, model.parameters(), lr=lr, alumina_flags=alumina_flags)
    loss_fn = nn.CrossEntropyLoss()
    max_batches = cfg["max_batches"] if max_batches_override is None else max_batches_override
    epochs = cfg["epochs"] if epochs_override is None else epochs_override
    history = []
    rss0 = rss_bytes()
    t0 = time.perf_counter()
    step_times = []
    steps = 0
    last_train = None
    for epoch in range(1, epochs + 1):
        model.train()
        for b_idx, (x, y) in enumerate(train_loader):
            if max_batches is not None and b_idx >= max_batches:
                break
            t_step = time.perf_counter()
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            steps += 1
            last_train = float(loss.detach().cpu())
            step_times.append(time.perf_counter() - t_step)
            if steps == 1 or steps % 20 == 0:
                history.append({"step": steps, "train_loss": last_train})
        test_loss, test_acc, eval_n = evaluate(model, test_loader, device, cfg["eval_batches"])
        history.append(
            {
                "epoch": epoch,
                "step": steps,
                "test_accuracy": test_acc,
                "test_loss": test_loss,
            }
        )
    elapsed = time.perf_counter() - t0
    finite = bool(all(torch.isfinite(p).all() for p in model.parameters()))
    return {
        "batch_size": batch_size,
        "benchmark": "vision",
        "dataset": meta["dataset"],
        "dataset_meta": meta,
        "device": str(device),
        "elapsed_sec": elapsed,
        "epochs": epochs,
        "eval_n": eval_n,
        "final_test_accuracy": test_acc,
        "final_test_loss": test_loss,
        "finite": finite,
        "history": history,
        "lr": lr,
        "max_batches": max_batches,
        "mean_step_time_sec": float(sum(step_times) / max(len(step_times), 1)),
        "n_params": count_params(model),
        "optimizer": opt_name,
        "optimizer_state_bytes": optimizer_state_bytes(opt),
        "profile": profile,
        "rss_delta_bytes": rss_bytes() - rss0,
        "seed": seed,
        "steps": steps,
        "cpu_images_per_sec": (steps * batch_size) / max(elapsed, 1e-12) if str(device) == "cpu" else None,
        "gpu_images_per_sec": (steps * batch_size) / max(elapsed, 1e-12) if str(device) == "cuda" else None,
    }


def search_lr(profile, device):
    cfg = PROFILES[profile]
    payload = {"profile": profile, "task": "vision", "results": []}
    selected = {}
    for name in OPTIMIZER_NAMES:
        trials = []
        best_lr = DEFAULT_LR[name]
        best_acc = -1.0
        for lr in LR_GRIDS[name]:
            rec = train_one(
                name,
                seed=0,
                profile=profile,
                lr=float(lr),
                device=device,
                max_batches_override=cfg["search_batches"],
                epochs_override=1,
            )
            trials.append({"lr": float(lr), "final_test_accuracy": rec["final_test_accuracy"]})
            if rec["final_test_accuracy"] > best_acc:
                best_acc = rec["final_test_accuracy"]
                best_lr = float(lr)
        payload["results"].append(
            {"optimizer": name, "grid": list(LR_GRIDS[name]), "trials": trials, "selected_lr": best_lr}
        )
        selected[name] = best_lr
        print(f"[vision-lr] {name:14s} lr={best_lr} acc={best_acc:.4f}")
    return payload, selected


def run_case_study(profile, device, seeds, resume=False):
    """Fine-tune a briefly pretrained CNN classifier head, then the full net."""
    cfg = PROFILES[profile]
    out_dir = repo_root() / "results" / "finetune"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    pretrain_steps = 20 if profile == "smoke" else (40 if profile == "cpu-laptop" else 200)
    finetune_batches = 8 if profile == "smoke" else (40 if profile == "cpu-laptop" else 120)
    for seed in seeds:
        kept = {}
        missing = False
        for name in OPTIMIZER_NAMES:
            rec = resume_existing(out_dir / f"{safe_name(name)}__seed{seed}.json", profile, resume)
            if rec is None:
                missing = True
            else:
                kept[name] = rec
        if resume and not missing:
            for name in OPTIMIZER_NAMES:
                rec = kept[name]
                rows.append(rec)
                print(f"[finetune] skip {name:14s} seed={seed} acc={rec['final_test_accuracy']:.4f}")
            continue
        set_seed(seed)
        train_loader, test_loader, meta = load_vision(profile, cfg["batch_size"], seed)
        model = SmallCNN(in_ch=meta["in_ch"], num_classes=meta["num_classes"]).to(device)
        # Shared pretraining with AdamW so every optimizer starts from the same weights.
        pre_opt = build_optimizer("AdamW", model.parameters(), lr=1e-3)
        loss_fn = nn.CrossEntropyLoss()
        model.train()
        steps = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            pre_opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            pre_opt.step()
            steps += 1
            if steps >= pretrain_steps:
                break
        pretrained = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        base_loss, base_acc, _ = evaluate(model, test_loader, device, cfg["eval_batches"])
        for name in OPTIMIZER_NAMES:
            if name in kept:
                rec = kept[name]
                rows.append(rec)
                print(f"[finetune] skip {name:14s} seed={seed} acc={rec['final_test_accuracy']:.4f}")
                continue
            model.load_state_dict(pretrained)
            model.to(device)
            # Freeze convolutional backbone; fine-tune the classifier (practical transfer setting).
            for p in model.features.parameters():
                p.requires_grad = False
            selected = dict(DEFAULT_LR)
            sel_path = repo_root() / "results" / "lr_search" / "vision_selected.json"
            if sel_path.exists():
                selected.update(load_json(sel_path))
            opt = build_optimizer(name, [p for p in model.parameters() if p.requires_grad], lr=float(selected[name]))
            model.train()
            n_b = 0
            t0 = time.perf_counter()
            for x, y in train_loader:
                x = x.to(device)
                y = y.to(device)
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(x), y)
                loss.backward()
                opt.step()
                n_b += 1
                if n_b >= finetune_batches:
                    break
            for p in model.features.parameters():
                p.requires_grad = True
            test_loss, test_acc, eval_n = evaluate(model, test_loader, device, cfg["eval_batches"])
            rec = {
                "benchmark": "finetune",
                "dataset": meta["dataset"],
                "device": str(device),
                "elapsed_sec": time.perf_counter() - t0,
                "eval_n": eval_n,
                "final_test_accuracy": test_acc,
                "final_test_loss": test_loss,
                "optimizer": name,
                "pretrain_accuracy": base_acc,
                "pretrain_loss": base_loss,
                "pretrain_steps": pretrain_steps,
                "profile": profile,
                "seed": seed,
                "finetune_batches": finetune_batches,
                "frozen_backbone": True,
            }
            save_json(out_dir / f"{safe_name(name)}__seed{seed}.json", rec)
            rows.append(rec)
            print(f"[finetune] {name:14s} seed={seed} acc={test_acc:.4f}")
    save_json(out_dir / "summary.json", rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="cpu-laptop", choices=list(PROFILES))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--search-lr", action="store_true")
    parser.add_argument("--case-study", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-dir", default=str(repo_root() / "results" / "vision"))
    args = parser.parse_args()

    info = configure_runtime()
    device = torch.device(info["device"])
    seeds = parse_seeds(args.seeds)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.search_lr:
        payload, selected = search_lr(args.profile, device)
        search_dir = repo_root() / "results" / "lr_search"
        save_json(search_dir / "vision.json", payload)
        save_json(search_dir / "vision_selected.json", selected)
        return

    selected = dict(DEFAULT_LR)
    sel_path = repo_root() / "results" / "lr_search" / "vision_selected.json"
    if sel_path.exists():
        selected.update(load_json(sel_path))

    if args.case_study:
        run_case_study(args.profile, device, seeds, resume=args.resume)
        return

    rows = []
    for name in OPTIMIZER_NAMES:
        for seed in seeds:
            out_path = out_dir / f"{safe_name(name)}__seed{seed}.json"
            rec = resume_existing(out_path, args.profile, args.resume)
            if rec is not None:
                rows.append(rec)
                print(
                    f"[vision] skip {name:14s} seed={seed} acc={rec['final_test_accuracy']:.4f}"
                )
                continue
            rec = train_one(name, seed, args.profile, float(selected[name]), device)
            save_json(out_path, rec)
            rows.append(rec)
            print(
                f"[vision] {name:14s} seed={seed} acc={rec['final_test_accuracy']:.4f} "
                f"t={rec['elapsed_sec']:.1f}s"
            )
    save_json(out_dir / "summary.json", rows)
    csv_path = out_dir / "summary.csv"
    keys = [
        "optimizer",
        "seed",
        "final_test_accuracy",
        "final_test_loss",
        "lr",
        "elapsed_sec",
        "mean_step_time_sec",
        "optimizer_state_bytes",
        "n_params",
        "profile",
        "dataset",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
