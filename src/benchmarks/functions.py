"""Ill-conditioned and noisy non-convex objectives."""

from __future__ import annotations

import torch


def rosenbrock(x: torch.Tensor) -> torch.Tensor:
    return torch.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)


def beale_2d(x: torch.Tensor) -> torch.Tensor:
    # Use the first two coordinates; remaining coordinates, if present, add a weak quadratic.
    a = x[0]
    b = x[1]
    val = (1.5 - a + a * b) ** 2 + (2.25 - a + a * b**2) ** 2 + (2.625 - a + a * b**3) ** 2
    if x.numel() > 2:
        val = val + 1e-3 * torch.sum(x[2:] ** 2)
    return val


def make_ill_quadratic(dim: int, cond: float, device: torch.device, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=g))
    eig = torch.logspace(0, torch.log10(torch.tensor(cond)), dim)
    a = (q * eig) @ q.T
    return a.to(device=device, dtype=torch.float32)


def quadratic(x: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    return 0.5 * x @ (matrix @ x)


PROBLEMS = {
    "rosenbrock": {"dim": 20, "start_scale": 1.5},
    "beale": {"dim": 2, "start_scale": 2.5},
    "noisy_quadratic": {"dim": 32, "cond": 1e4, "noise_std": 0.05},
    "sparse_quadratic": {"dim": 32, "cond": 1e4, "sparsity": 0.9, "noise_std": 0.01},
}
