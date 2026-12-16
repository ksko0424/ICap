# ICap — IC-Anchored Projection

[한국어](README.ko.md) · [Examples](examples/) · [Tests](tests/test_icap.py) · [MIT license](LICENSE)

A PyTorch implementation of IC-Anchored Projection for physics-informed neural networks.

Choose one loss as the anchor. ICap removes the component of each other gradient that opposes the anchor, then sums the gradients.

![With anchor (1, 0), projecting (-2, 1) gives (0, 1). The gradient sum changes from (-1, 1) to (1, 1).](docs/projection.svg)

## Quick start

With Python 3.10+ and PyTorch 2.0+ installed, run from the repository root.

```bash
python -m pip install .
python -m examples.two_tasks
```

Try the vectors in the diagram directly.

```python
import torch
from icap_torch import aggregate

gradients = torch.tensor([[1., 0.], [-2., 1.]])
print(aggregate(gradients, anchor=0))  # tensor([1., 1.])
```

## Training loop

For a physics-informed model, put the initial-condition loss first and choose `anchor=0`.

```python
from icap_torch import backward

optimizer.zero_grad(set_to_none=True)
backward([initial_loss, boundary_loss, residual_loss], model.parameters(), anchor=0)
optimizer.step()
```

Pass scalar losses and dense `float32` or `float64` parameters on one device. `backward` accumulates into `.grad`. The projection acts on raw gradients. The optimizer step can still increase the anchor loss.

## CPU examples

- [Two tasks](examples/two_tasks.py) takes one SGD step with the gradients shown above.
- [Exponential decay](examples/decay.py) fits $u'(t)+u(t)=0$ with $u(0)=1$. Run `python -m examples.decay`.

Both examples generate their inputs locally. Run the tests with `python -m unittest discover -s tests`.
