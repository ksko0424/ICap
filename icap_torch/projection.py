"""A single anchor and independent projections in the full parameter space."""

import math
from collections.abc import Iterable

import torch
from torch import Tensor


def _check_options(count: int, anchor: int, eps: float) -> None:
    if (
        not isinstance(anchor, int)
        or isinstance(anchor, bool)
        or not 0 <= anchor < count
    ):
        raise ValueError("anchor must be a valid zero-based task index")
    if not math.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and nonnegative")


def project(gradients: Tensor, *, anchor: int = 0, eps: float = 1e-12) -> Tensor:
    """Return corrected rows of a dense (tasks, parameters) gradient matrix.

    A row is the flattened gradient of one loss across all trainable parameters.
    The anchor and aligned rows are unchanged. Norms at or below eps are
    treated as zero for deciding whether to project. The input is never mutated.
    """
    if gradients.ndim != 2 or gradients.numel() == 0:
        raise ValueError("expected a nonempty (tasks, parameters) matrix")
    if gradients.layout != torch.strided or gradients.dtype not in (
        torch.float32,
        torch.float64,
    ):
        raise TypeError("gradients must be dense float32 or float64 tensors")
    _check_options(gradients.shape[0], anchor, eps)

    # Positive row scaling keeps the norm calculation in range for very large
    # or small inputs. Restore the original scale only on corrected rows.
    scale = gradients.abs().amax(dim=1)
    if not torch.isfinite(scale).all():
        raise ValueError("gradients must be finite")
    scaled = gradients / torch.where(scale > 0, scale, 1.0)[:, None]
    norms = torch.linalg.vector_norm(scaled, dim=1)
    active = scale * norms > eps
    # Every nonzero scaled row has a unit-magnitude entry, hence norm >= 1.
    unit = scaled[anchor] / norms[anchor].clamp_min(1.0)
    alignment = scaled @ unit
    conflict = active[anchor] & active & (alignment < 0)
    projected = (scaled - alignment[:, None] * unit) * scale[:, None]
    return torch.where(conflict[:, None], projected, gradients)


def aggregate(gradients: Tensor, *, anchor: int = 0, eps: float = 1e-12) -> Tensor:
    """Project individual rows, then sum them into one flat gradient."""
    return project(gradients, anchor=anchor, eps=eps).sum(dim=0)


def backward(
    losses: Iterable[Tensor],
    parameters: Iterable[Tensor],
    *,
    anchor: int = 0,
    eps: float = 1e-12,
    retain_graph: bool = False,
) -> None:
    """Accumulate the projected gradient of scalar losses into parameter.grad.

    Pass the parameters once, in a stable order. A parameter unused by a task
    contributes zeros to that row. Frozen parameters and parameters unused by
    every task are left alone. The caller manages zero_grad() and step().
    """
    tasks = tuple(losses)
    params = tuple(p for p in parameters if p.requires_grad)
    _check_options(len(tasks), anchor, eps)
    if any(
        loss.ndim != 0 or not loss.requires_grad or not loss.is_floating_point()
        for loss in tasks
    ):
        raise ValueError("each loss must be a differentiable real scalar")
    if not params:
        raise ValueError("provide at least one trainable parameter")
    if len({id(p) for p in params}) != len(params):
        raise ValueError("duplicate parameter")
    if any(not p.is_leaf or p.layout != torch.strided for p in params):
        raise ValueError("parameters must be dense leaf tensors")
    if params[0].dtype not in (torch.float32, torch.float64) or any(
        p.dtype != params[0].dtype or p.device != params[0].device for p in params
    ):
        raise TypeError("parameters must share a device and a float32 or float64 dtype")

    rows = []
    used = [False] * len(params)
    for i, loss in enumerate(tasks):
        grads = torch.autograd.grad(
            loss,
            params,
            allow_unused=True,
            retain_graph=retain_graph or i + 1 < len(tasks),
        )
        parts = []
        for j, (param, grad) in enumerate(zip(params, grads)):
            if grad is None:
                parts.append(param.new_zeros(param.numel()))
            else:
                if grad.layout != torch.strided:
                    raise TypeError("sparse gradients are unsupported")
                used[j] = True
                parts.append(grad.reshape(-1))
        rows.append(torch.cat(parts))

    combined = aggregate(torch.stack(rows), anchor=anchor, eps=eps)
    chunks = combined.split([p.numel() for p in params])
    with torch.no_grad():
        for param, chunk, active in zip(params, chunks, used):
            if active:
                value = chunk.reshape_as(param)
                if param.grad is None:
                    param.grad = value.clone()
                else:
                    param.grad.add_(value)
