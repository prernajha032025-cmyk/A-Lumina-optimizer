"""Full ablation study of A-Lumina components across seeds."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from src.benchmarks.run_synthetic import PROFILES as SYN_PROFILES
from src.benchmarks.run_synthetic import run_one as run_synthetic_one
from src.benchmarks.run_vision import PROFILES as VIS_PROFILES
from src.benchmarks.run_vision import train_one as train_vision_one
from src.optimizers.baselines import DEFAULT_LR
from src.utils.runtime import (
    configure_runtime,
    load_json,
    parse_seeds,
    repo_root,
    resume_existing,
    safe_name,
    save_json,
)


VARIANTS = {
    "A-Lumina": {"use_rms_gate": True, "use_agreement_mask": True, "use_cautious_wd": True},
    "w/o-rms-gate": {"use_rms_gate": False, "use_agreement_mask": True, "use_cautious_wd": True},
    "w/o-agreement-mask": {"use_rms_gate": True, "use_agreement_mask": False, "use_cautious_wd": True},
    "w/o-cautious-wd": {"use_rms_gate": True, "use_agreement_mask": True, "use_cautious_wd": False},
    "Lumina-1": {"use_rms_gate": False, "use_agreement_mask": False, "use_cautious_wd": False},
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="cpu-laptop", choices=["smoke", "cpu-laptop", "gpu-full"])
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-dir", default=str(repo_root() / "results" / "ablations"))
    args = parser.parse_args()

    info = configure_runtime()
    device = torch.device(info["device"])
    seeds = parse_seeds(args.seeds)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    syn_steps = SYN_PROFILES[args.profile]["steps"]
    vis_profile = args.profile
    syn_lr = DEFAULT_LR["A-Lumina"]
    vis_lr = DEFAULT_LR["A-Lumina"]
    syn_sel = repo_root() / "results" / "lr_search" / "synthetic_selected.json"
    vis_sel = repo_root() / "results" / "lr_search" / "vision_selected.json"
    if syn_sel.exists():
        syn_lr = float(load_json(syn_sel).get("A-Lumina", syn_lr))
    if vis_sel.exists():
        vis_lr = float(load_json(vis_sel).get("A-Lumina", vis_lr))

    syn_rows = []
    vis_rows = []
    for variant, flags in VARIANTS.items():
        for seed in seeds:
            # Reuse synthetic runner by temporarily mapping variant onto A-Lumina flags
            # through a direct ALumina construction path in run_synthetic is not available,
            # so we call a thin wrapper here.
            syn_path = out_dir / f"syn__rosenbrock__{safe_name(variant)}__seed{seed}.json"
            rec = resume_existing(syn_path, args.profile, args.resume)
            if rec is None:
                rec = _run_synthetic_variant(variant, flags, seed, syn_steps, syn_lr, device, args.profile)
                save_json(syn_path, rec)
                print(f"[ablation-syn] {variant:20s} seed={seed} loss={rec['final_loss']:.6g}")
            else:
                print(f"[ablation-syn] skip {variant:20s} seed={seed} loss={rec['final_loss']}")
            syn_rows.append(rec)

            vis_path = out_dir / f"vis__{safe_name(variant)}__seed{seed}.json"
            vrec = resume_existing(vis_path, args.profile, args.resume)
            if vrec is None:
                vrec = _run_vision_variant(variant, flags, seed, vis_profile, vis_lr, device)
                save_json(vis_path, vrec)
                print(f"[ablation-vis] {variant:20s} seed={seed} acc={vrec['final_test_accuracy']:.4f}")
            else:
                print(f"[ablation-vis] skip {variant:20s} seed={seed} acc={vrec['final_test_accuracy']:.4f}")
            vis_rows.append(vrec)

    save_json(out_dir / "synthetic_summary.json", syn_rows)
    save_json(out_dir / "vision_summary.json", vis_rows)
    _write_csv(out_dir / "synthetic_summary.csv", syn_rows, ["variant", "seed", "final_loss", "profile"])
    _write_csv(out_dir / "vision_summary.csv", vis_rows, ["variant", "seed", "final_test_accuracy", "profile"])


def _run_synthetic_variant(variant, flags, seed, steps, lr, device, profile):
    from src.optimizers.alumina import ALumina
    from src.benchmarks.functions import rosenbrock
    from src.utils.runtime import rss_bytes, set_seed
    import time

    set_seed(seed)
    dim = 20
    x = torch.full((dim,), -1.2, device=device) + 0.05 * torch.randn(dim, device=device)
    x[1::2] = 1.0
    x = torch.nn.Parameter(x)
    opt = ALumina(
        [x],
        lr=lr,
        use_rms_gate=flags["use_rms_gate"],
        use_agreement_mask=flags["use_agreement_mask"],
        use_cautious_wd=flags["use_cautious_wd"],
    )
    rss0 = rss_bytes()
    t0 = time.perf_counter()
    last = None
    history = []
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        loss = rosenbrock(x)
        loss.backward()
        opt.step()
        last = float(loss.detach().cpu())
        if step == 1 or step == steps or step % max(1, steps // 10) == 0:
            history.append({"step": step, "loss": last})
    return {
        "benchmark": "ablation-synthetic",
        "device": str(device),
        "elapsed_sec": time.perf_counter() - t0,
        "final_loss": last,
        "flags": flags,
        "history": history,
        "lr": lr,
        "optimizer": "A-Lumina",
        "optimizer_state_bytes": opt.state_memory_bytes(),
        "problem": "rosenbrock",
        "profile": profile,
        "rss_delta_bytes": rss_bytes() - rss0,
        "seed": seed,
        "steps": steps,
        "variant": variant,
        "finite": bool(torch.isfinite(x).all()),
    }


def _run_vision_variant(variant, flags, seed, profile, lr, device):
    rec = train_vision_one(
        "A-Lumina",
        seed,
        profile,
        lr,
        device,
        alumina_flags=flags,
    )
    rec["benchmark"] = "ablation-vision"
    rec["variant"] = variant
    rec["flags"] = flags
    return rec


def _write_csv(path: Path, rows: list[dict], keys: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
