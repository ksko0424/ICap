"""Compare two regression objectives after one SGD step."""

import torch

from icap_torch import backward


def one_step(method: str) -> tuple[float, float]:
    # At w = (0, 0), the gradients are (1, 0) and (-2, 1).
    w = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    optimizer = torch.optim.SGD([w], lr=0.1)
    primary = 0.5 * (w[0] + 1).square()
    auxiliary = 0.5 * ((w[0] - 2).square() + (w[1] + 1).square())

    optimizer.zero_grad(set_to_none=True)
    if method == "icap":
        backward([primary, auxiliary], [w], anchor=0)
    elif method == "sum":
        (primary + auxiliary).backward()
    else:
        raise ValueError(method)
    optimizer.step()

    with torch.no_grad():
        return primary.item(), (0.5 * (w[0] + 1).square()).item()


if __name__ == "__main__":
    for name in ("sum", "icap"):
        before, after = one_step(name)
        print(f"{name:>4}  primary loss  {before:.3f} -> {after:.3f}")
