"""Automated integrity gate for A-Lumina.

Checks:
- exact 0.5x optimizer-state bytes versus FP32 AdamW
- NaN/Inf stress tests (zero, spiked, ill-conditioned gradients)
- sparse-gradient rejection
- determinism / checksum matching
- fp16 parameter writeback with float32 momentum
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn as nn

from src.optimizers.alumina import ALumina
from src.optimizers.baselines import AdamWCounted, optimizer_state_bytes
from src.utils.runtime import configure_runtime, repo_root, save_json, set_seed


class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(32, 64),
            nn.Tanh(),
            nn.Linear(64, 16),
            nn.Tanh(),
            nn.Linear(16, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _param_bytes(model: nn.Module) -> int:
    return int(sum(p.numel() * p.element_size() for p in model.parameters()))


def _checksum_params(model: nn.Module) -> str:
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def check_memory(device: torch.device) -> dict:
    set_seed(0)
    model = TinyMLP().to(device)
    x = torch.randn(8, 32, device=device)
    y = torch.randint(0, 4, (8,), device=device)
    loss_fn = nn.CrossEntropyLoss()

    alumina = ALumina(model.parameters(), lr=1e-3)
    loss_fn(model(x), y).backward()
    alumina.step()
    alumina_bytes = alumina.state_memory_bytes()

    model2 = TinyMLP().to(device)
    model2.load_state_dict(model.state_dict())
    adam = AdamWCounted(model2.parameters(), lr=1e-3)
    loss_fn(model2(x), y).backward()
    adam.step()
    adam_bytes = optimizer_state_bytes(adam)

    param_bytes = _param_bytes(TinyMLP())
    ratio = alumina_bytes / max(adam_bytes, 1)
    passed = (
        alumina_bytes == param_bytes
        and adam_bytes == 2 * param_bytes
        and abs(ratio - 0.5) < 1e-12
    )
    return {
        "adamw_state_bytes": adam_bytes,
        "alumina_state_bytes": alumina_bytes,
        "expected_adamw_bytes": 2 * param_bytes,
        "expected_alumina_bytes": param_bytes,
        "expected_ratio": 0.5,
        "note": "Bytes count parameter-shaped state tensors and exclude the scalar step counter.",
        "param_bytes": param_bytes,
        "passed": bool(passed),
        "ratio": ratio,
    }


def _stress_step(mode: str, device: torch.device) -> dict:
    set_seed(1)
    model = TinyMLP().to(device)
    opt = ALumina(model.parameters(), lr=1e-3)
    finite = True
    steps = 12
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        for p in model.parameters():
            if mode == "zero":
                p.grad = torch.zeros_like(p)
            elif mode == "spiked":
                g = torch.randn_like(p)
                g.view(-1)[0] = 1e6
                p.grad = g
            elif mode == "ill":
                g = torch.randn_like(p) * (10.0 ** (i % 5))
                p.grad = g
            else:
                p.grad = torch.randn_like(p) * 0.1
        opt.step()
        for p in model.parameters():
            if not torch.isfinite(p).all():
                finite = False
        for state in opt.state.values():
            mom = state.get("momentum")
            if mom is not None and not torch.isfinite(mom).all():
                finite = False
    return {"passed": bool(finite), "steps": steps}


def check_nan_inf(device: torch.device) -> dict:
    modes = {name: _stress_step(name, device) for name in ("normal", "zero", "spiked", "ill")}
    return {"modes": modes, "passed": all(v["passed"] for v in modes.values())}


def check_sparse(device: torch.device) -> dict:
    p = nn.Parameter(torch.randn(4, 3, device=device))
    opt = ALumina([p], lr=1e-3)
    idx = torch.tensor([[0, 1], [1, 2]], device=device)
    val = torch.tensor([1.0, 2.0], device=device)
    p.grad = torch.sparse_coo_tensor(idx, val, size=p.shape)
    raised = False
    try:
        opt.step()
    except RuntimeError:
        raised = True
    return {"passed": bool(raised), "raised_runtime_error": bool(raised)}


def _run_det(seed: int, device: torch.device, steps: int = 25) -> tuple[str, float]:
    set_seed(seed)
    model = TinyMLP().to(device)
    opt = ALumina(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    last = 0.0
    for _ in range(steps):
        x = torch.randn(16, 32, device=device)
        y = torch.randint(0, 4, (16,), device=device)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        last = float(loss.detach().cpu())
    return _checksum_params(model), last


def check_determinism(device: torch.device) -> dict:
    a_sum, a_loss = _run_det(123, device)
    b_sum, b_loss = _run_det(123, device)
    passed = a_sum == b_sum and abs(a_loss - b_loss) < 1e-12
    return {
        "checksum_a": a_sum,
        "checksum_b": b_sum,
        "final_loss_a": a_loss,
        "final_loss_b": b_loss,
        "passed": bool(passed),
        "seed": 123,
        "steps": 25,
    }


def check_fp16_writeback(device: torch.device) -> dict:
    set_seed(7)
    model = TinyMLP().to(device).half()
    opt = ALumina(model.parameters(), lr=1e-3)
    x = torch.randn(8, 32, device=device, dtype=torch.float16)
    y = torch.randint(0, 4, (8,), device=device)
    logits = model(x).float()
    loss = nn.CrossEntropyLoss()(logits, y)
    loss.backward()
    opt.step()
    param_dtype = str(next(model.parameters()).dtype)
    mom_dtype = str(next(iter(opt.state.values()))["momentum"].dtype)
    finite = all(torch.isfinite(p.float()).all() for p in model.parameters())
    passed = param_dtype == "torch.float16" and mom_dtype == "torch.float32" and bool(finite)
    return {
        "momentum_dtype": mom_dtype,
        "param_dtype": param_dtype,
        "passed": bool(passed),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default=str(repo_root() / "results" / "integrity_report.json"),
    )
    args = parser.parse_args()
    info = configure_runtime(seed=0)
    device = torch.device(info["device"])

    report = {
        "determinism": check_determinism(device),
        "device": str(device),
        "fp16_writeback": check_fp16_writeback(device),
        "memory": check_memory(device),
        "nan_inf": check_nan_inf(device),
        "sparse_guard": check_sparse(device),
    }
    report["passed"] = all(
        report[k]["passed"]
        for k in ("determinism", "fp16_writeback", "memory", "nan_inf", "sparse_guard")
    )
    save_json(args.out, report)
    print(json.dumps({"passed": report["passed"], "out": str(Path(args.out))}, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
