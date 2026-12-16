"""Fit u'(t) + u(t) = 0, u(0) = 1. The analytic solution is for evaluation only."""

import argparse

import torch
from torch import nn

from icap_torch import backward


def fit(model: nn.Module, steps: int) -> tuple[float, float]:
    """Return the absolute initial error and RMSE on a finer grid."""
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    t = torch.linspace(0, 1, 32).reshape(-1, 1).requires_grad_()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        t.grad = None
        u = model(t)
        (du,) = torch.autograd.grad(u.sum(), t, create_graph=True)
        initial = (u[0, 0] - 1).square()
        residual = (du + u).square().mean()
        backward([initial, residual], model.parameters(), anchor=0)
        optimizer.step()

    with torch.no_grad():
        grid = torch.linspace(0, 1, 201).reshape(-1, 1)
        pred = model(grid)
        error = pred - torch.exp(-grid)
        return error[0, 0].abs().item(), error.square().mean().sqrt().item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    torch.manual_seed(args.seed)
    model = nn.Sequential(
        nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 1)
    )
    print(f"CPU | seed={args.seed} | steps={args.steps} | 32 training points")
    initial, rmse = fit(model, args.steps)
    print(f"|u(0) - 1| = {initial:.3e}")
    print(f"RMSE on 201 points = {rmse:.3e}")


if __name__ == "__main__":
    main()
