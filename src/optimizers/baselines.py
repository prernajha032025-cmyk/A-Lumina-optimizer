"""Baseline optimizers: AdamW, Lion, C-AdamW, C-Lion, Adafactor, SGD+Momentum.

C-AdamW and C-Lion follow Liang et al. (Cautious Optimizers): mask coordinates
where the proposed update and the gradient disagree in sign, then rescale by
dim / (nnz + 1). Adafactor is implemented locally so a missing optional package
cannot break the CPU pipeline. If ``transformers.optimization.Adafactor`` is
importable it can be requested with ``prefer_hf_adafactor=True``.
"""

from __future__ import annotations

from typing import Any, Iterable

import torch
from torch.optim import SGD, AdamW, Optimizer


def _param_shaped_state_bytes(opt: Optimizer) -> int:
    total = 0
    for group in opt.param_groups:
        for p in group["params"]:
            state = opt.state.get(p, {})
            for key, value in state.items():
                if key == "step" or not torch.is_tensor(value):
                    continue
                total += int(value.numel() * value.element_size())
    return total


def optimizer_state_bytes(opt: Optimizer) -> int:
    if hasattr(opt, "state_memory_bytes") and callable(opt.state_memory_bytes):
        return int(opt.state_memory_bytes())
    return _param_shaped_state_bytes(opt)


class Lion(Optimizer):
    """Lion (Chen et al., 2023): single-state sign-momentum optimizer."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.01,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid betas: {betas}")
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            wd = float(group["weight_decay"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("Lion does not support sparse gradients")
                g = p.grad.detach().float()
                theta = p.data.float()
                state = self.state[p]
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(theta)
                m = state["exp_avg"]
                update = m.mul(beta1).add(g, alpha=1.0 - beta1).sign()
                if wd != 0.0:
                    theta = theta - lr * wd * theta
                theta = theta - lr * update
                m.mul_(beta2).add_(g, alpha=1.0 - beta2)
                p.data.copy_(theta.to(dtype=p.data.dtype))
                state["exp_avg"] = m
        return loss

    def state_memory_bytes(self) -> int:
        return _param_shaped_state_bytes(self)


class CAdamW(Optimizer):
    """Cautious AdamW (Liang et al.): AdamW update with sign-agreement masking."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        mask_xi: float = 1.0,
    ) -> None:
        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, mask_xi=mask_xi
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            xi = float(group["mask_xi"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("CAdamW does not support sparse gradients")
                g = p.grad.detach().float()
                theta = p.data.float()
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(theta)
                    state["exp_avg_sq"] = torch.zeros_like(theta)
                state["step"] = int(state["step"]) + 1
                t = state["step"]
                m = state["exp_avg"]
                v = state["exp_avg_sq"]
                m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                m_hat = m / (1.0 - beta1**t)
                v_hat = v / (1.0 - beta2**t)
                u = m_hat / (v_hat.sqrt() + eps)
                mask = (u * g > 0).to(dtype=u.dtype)
                scale = float(u.numel()) / (float(mask.sum().item()) + xi)
                u = u * mask * scale
                if wd != 0.0:
                    theta = theta - lr * wd * theta
                theta = theta - lr * u
                p.data.copy_(theta.to(dtype=p.data.dtype))
        return loss

    def state_memory_bytes(self) -> int:
        return _param_shaped_state_bytes(self)


class CLion(Optimizer):
    """Cautious Lion (Liang et al.): Lion sign update with agreement masking."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.01,
        mask_xi: float = 1.0,
    ) -> None:
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay, mask_xi=mask_xi)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            wd = float(group["weight_decay"])
            xi = float(group["mask_xi"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("CLion does not support sparse gradients")
                g = p.grad.detach().float()
                theta = p.data.float()
                state = self.state[p]
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(theta)
                m = state["exp_avg"]
                interp = m.mul(beta1).add(g, alpha=1.0 - beta1)
                u = interp.sign()
                mask = (u * g > 0).to(dtype=u.dtype)
                scale = float(u.numel()) / (float(mask.sum().item()) + xi)
                u = u * mask * scale
                if wd != 0.0:
                    theta = theta - lr * wd * theta
                theta = theta - lr * u
                m.mul_(beta2).add_(g, alpha=1.0 - beta2)
                p.data.copy_(theta.to(dtype=p.data.dtype))
                state["exp_avg"] = m
        return loss

    def state_memory_bytes(self) -> int:
        return _param_shaped_state_bytes(self)


class Adafactor(Optimizer):
    """Local Adafactor with optional factored second moments (Shazeer and Stern, 2018)."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        eps: float = 1e-30,
        clip_threshold: float = 1.0,
        decay_rate: float = -0.8,
        beta1: float | None = None,
        weight_decay: float = 0.01,
        scale_parameter: bool = False,
        relative_step: bool = False,
        warmup_init: bool = False,
    ) -> None:
        defaults = dict(
            lr=lr,
            eps=eps,
            clip_threshold=clip_threshold,
            decay_rate=decay_rate,
            beta1=beta1,
            weight_decay=weight_decay,
            scale_parameter=scale_parameter,
            relative_step=relative_step,
            warmup_init=warmup_init,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _rms(t: torch.Tensor) -> torch.Tensor:
        return t.float().pow(2).mean().sqrt()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            eps = float(group["eps"])
            clip = float(group["clip_threshold"])
            decay_rate = float(group["decay_rate"])
            beta1 = group["beta1"]
            wd = float(group["weight_decay"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("Adafactor does not support sparse gradients")
                g = p.grad.detach().float()
                theta = p.data.float()
                state = self.state[p]
                factored = g.ndim >= 2
                if len(state) == 0:
                    state["step"] = 0
                    if factored:
                        state["exp_avg_sq_row"] = torch.zeros(
                            g.shape[:-1], dtype=torch.float32, device=g.device
                        )
                        state["exp_avg_sq_col"] = torch.zeros(
                            g.shape[:-2] + g.shape[-1:],
                            dtype=torch.float32,
                            device=g.device,
                        )
                    else:
                        state["exp_avg_sq"] = torch.zeros_like(theta)
                    if beta1 is not None:
                        state["exp_avg"] = torch.zeros_like(theta)
                state["step"] = int(state["step"]) + 1
                t = float(state["step"])
                rho = min(1.0 - t**decay_rate, 1.0 - 1e-8)
                update_sq = g.pow(2) + eps
                if factored:
                    row = state["exp_avg_sq_row"]
                    col = state["exp_avg_sq_col"]
                    row.mul_(rho).add_(update_sq.mean(dim=-1), alpha=1.0 - rho)
                    col.mul_(rho).add_(update_sq.mean(dim=-2), alpha=1.0 - rho)
                    r_factor = (
                        row / row.mean(dim=-1, keepdim=True).clamp_min(eps)
                    ).rsqrt()
                    c_factor = col.rsqrt()
                    update = g * r_factor.unsqueeze(-1) * c_factor.unsqueeze(-2)
                else:
                    v = state["exp_avg_sq"]
                    v.mul_(rho).add_(update_sq, alpha=1.0 - rho)
                    update = g * v.rsqrt()
                if beta1 is not None:
                    m = state["exp_avg"]
                    m.mul_(beta1).add_(update, alpha=1.0 - beta1)
                    update = m
                rms = self._rms(update)
                update = update / max(1.0, float(rms / clip))
                if wd != 0.0:
                    theta = theta - lr * wd * theta
                theta = theta - lr * update
                p.data.copy_(theta.to(dtype=p.data.dtype))
        return loss

    def state_memory_bytes(self) -> int:
        return _param_shaped_state_bytes(self)


class SGDMomentum(SGD):
    """SGD with classical momentum; wrapper for a uniform factory API."""

    def __init__(
        self,
        params,
        lr: float = 0.05,
        momentum: float = 0.9,
        weight_decay: float = 0.01,
        nesterov: bool = False,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
        )

    def state_memory_bytes(self) -> int:
        return _param_shaped_state_bytes(self)


class AdamWCounted(AdamW):
    """AdamW with a state_memory_bytes helper."""

    def state_memory_bytes(self) -> int:
        return _param_shaped_state_bytes(self)


def _maybe_hf_adafactor(params, **kwargs):
    try:
        from transformers.optimization import Adafactor as HFAdafactor  # type: ignore
    except Exception:
        return None
    return HFAdafactor(params, **kwargs)


OPTIMIZER_NAMES = (
    "A-Lumina",
    "AdamW",
    "C-AdamW",
    "Lion",
    "C-Lion",
    "Adafactor",
    "SGD+Momentum",
)

DEFAULT_LR = {
    "A-Lumina": 1e-3,
    "AdamW": 1e-3,
    "C-AdamW": 1e-3,
    "Lion": 3e-4,
    "C-Lion": 3e-4,
    "Adafactor": 1e-3,
    "SGD+Momentum": 1e-3,
    "Lumina-1": 1e-3,
}

# Equal-cardinality learning-rate search grids.
LR_GRIDS = {
    "A-Lumina": (3e-4, 1e-3, 3e-3),
    "AdamW": (3e-4, 1e-3, 3e-3),
    "C-AdamW": (3e-4, 1e-3, 3e-3),
    "Lion": (1e-4, 3e-4, 1e-3),
    "C-Lion": (1e-4, 3e-4, 1e-3),
    "Adafactor": (3e-4, 1e-3, 3e-3),
    "SGD+Momentum": (1e-4, 3e-4, 1e-3),
    "Lumina-1": (3e-4, 1e-3, 3e-3),
}


def build_optimizer(
    name: str,
    params,
    lr: float | None = None,
    weight_decay: float = 0.01,
    beta: float = 0.9,
    prefer_hf_adafactor: bool = False,
    alumina_flags: dict[str, bool] | None = None,
) -> Optimizer:
    from .alumina import ALumina

    lr = float(DEFAULT_LR[name] if lr is None else lr)
    flags = alumina_flags or {}
    if name == "A-Lumina":
        return ALumina(
            params,
            lr=lr,
            beta=beta,
            weight_decay=weight_decay,
            use_rms_gate=flags.get("use_rms_gate", True),
            use_agreement_mask=flags.get("use_agreement_mask", True),
            use_cautious_wd=flags.get("use_cautious_wd", True),
        )
    if name == "Lumina-1":
        return ALumina(
            params,
            lr=lr,
            beta=beta,
            weight_decay=weight_decay,
            use_rms_gate=False,
            use_agreement_mask=False,
            use_cautious_wd=False,
        )
    if name == "AdamW":
        return AdamWCounted(params, lr=lr, betas=(beta, 0.999), weight_decay=weight_decay)
    if name == "C-AdamW":
        return CAdamW(params, lr=lr, betas=(beta, 0.999), weight_decay=weight_decay)
    if name == "Lion":
        return Lion(params, lr=lr, betas=(beta, 0.99), weight_decay=weight_decay)
    if name == "C-Lion":
        return CLion(params, lr=lr, betas=(beta, 0.99), weight_decay=weight_decay)
    if name == "Adafactor":
        if prefer_hf_adafactor:
            hf = _maybe_hf_adafactor(
                params, lr=lr, weight_decay=weight_decay, relative_step=False
            )
            if hf is not None:
                return hf
        return Adafactor(params, lr=lr, weight_decay=weight_decay)
    if name == "SGD+Momentum":
        return SGDMomentum(params, lr=lr, momentum=beta, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer: {name}")
