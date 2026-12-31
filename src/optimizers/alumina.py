"""A-Lumina: Agreement-Gated, RMS-Scaled Single-State Optimizer.

Update (per parameter tensor), all arithmetic in float32:

    m_t      = beta * m_{t-1} + (1 - beta) * g_t
    gamma_t  = rms(g_t)
    s_t      = 1 / (gamma_t + eps)              # on-the-fly RMS scale
    c_t      = 1(m_t * g_t > 0)
    c_hat_t  = c_t / (mean(c_t) + mask_eps)
    u_t      = m_t * s_t * c_hat_t              # ablations may drop factors
    u_t      <- clip_rms(u_t, tau)              # tau = update_clip
    mask_wd  = 1(u_t * theta_t >= 0)            # cautious decoupled WD
    theta    <- theta - lr * lambda * mask_wd * theta - lr * u_t

Single optimizer state buffer: the EMA momentum m_t.

Sign-agreement masking and cautious weight decay are prior art
(Liang et al.; Chen et al.). A-Lumina is a controlled single-state
composition of those mechanisms with on-the-fly RMS gating.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

import torch
from torch.optim import Optimizer


def _tensor_rms(t: torch.Tensor) -> torch.Tensor:
    """Root-mean-square of a tensor, with an empty-tensor guard."""
    if t.numel() == 0:
        return t.new_zeros(())
    return t.float().pow(2).mean().sqrt()


class ALumina(Optimizer):
    """Drop-in PyTorch optimizer with O(d) state and explicit ablation flags."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        beta: float = 0.9,
        weight_decay: float = 0.01,
        eps: float = 1e-8,
        mask_eps: float = 1e-8,
        update_clip: float = 10.0,
        use_rms_gate: bool = True,
        use_agreement_mask: bool = True,
        use_cautious_wd: bool = True,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= beta < 1.0:
            raise ValueError(f"Invalid beta: {beta}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if eps <= 0.0 or mask_eps <= 0.0:
            raise ValueError("eps and mask_eps must be positive")
        if update_clip <= 0.0:
            raise ValueError("update_clip must be positive")
        defaults = dict(
            lr=lr,
            beta=beta,
            weight_decay=weight_decay,
            eps=eps,
            mask_eps=mask_eps,
            update_clip=update_clip,
            use_rms_gate=use_rms_gate,
            use_agreement_mask=use_agreement_mask,
            use_cautious_wd=use_cautious_wd,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta = float(group["beta"])
            wd = float(group["weight_decay"])
            eps = float(group["eps"])
            mask_eps = float(group["mask_eps"])
            update_clip = float(group["update_clip"])
            use_rms = bool(group["use_rms_gate"])
            use_mask = bool(group["use_agreement_mask"])
            use_cwd = bool(group["use_cautious_wd"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError(
                        "ALumina does not support sparse gradients; "
                        "densify the gradient or use a sparse-aware optimizer."
                    )

                grad = p.grad.detach()
                g = grad.float()
                theta = p.data.float()

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["momentum"] = torch.zeros_like(theta, dtype=torch.float32)

                state["step"] = int(state["step"]) + 1
                m = state["momentum"]
                if m.dtype != torch.float32:
                    m = m.float()
                    state["momentum"] = m

                m.mul_(beta).add_(g, alpha=1.0 - beta)

                u = m
                if use_rms:
                    rms = _tensor_rms(g)
                    u = u / (rms + eps)

                if use_mask:
                    agree = (m * g > 0).to(dtype=u.dtype)
                    scale = 1.0 / (agree.mean() + mask_eps)
                    u = u * agree * scale

                u_rms = _tensor_rms(u)
                if float(u_rms) > update_clip:
                    u = u * (update_clip / (u_rms + eps))

                if wd != 0.0:
                    if use_cwd:
                        wd_mask = (u * theta >= 0).to(dtype=theta.dtype)
                        theta = theta - lr * wd * wd_mask * theta
                    else:
                        theta = theta - lr * wd * theta

                theta = theta - lr * u

                if not torch.isfinite(theta).all():
                    continue

                p.data.copy_(theta.to(dtype=p.data.dtype))
                state["momentum"] = m

        return loss

    def state_memory_bytes(self) -> int:
        """Bytes of parameter-shaped optimizer state (excludes scalar step)."""
        total = 0
        for state in self.state.values():
            for key, value in state.items():
                if key == "step":
                    continue
                if torch.is_tensor(value):
                    total += int(value.numel() * value.element_size())
        return total
