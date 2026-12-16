# ICap — IC-Anchored Projection

[English](README.md) · [예제](examples/) · [테스트](tests/test_icap.py) · [MIT 라이선스](LICENSE)

물리 정보 신경망을 위한 IC-Anchored Projection을 PyTorch로 구현했습니다.

손실 하나를 기준으로 정하면 ICap은 나머지 기울기에서 기준과 반대되는 성분만 제거한 뒤 모두 더합니다.

![기준 기울기가 (1, 0)이면 (-2, 1)은 (0, 1)로 바뀝니다. 두 기울기의 합은 (-1, 1)에서 (1, 1)이 됩니다.](docs/projection.svg)

## 바로 실행하기

Python 3.10 이상과 PyTorch 2.0 이상을 준비한 뒤 저장소 최상위 폴더에서 실행합니다.

```bash
python -m pip install .
python -m examples.two_tasks
```

그림에 나온 벡터를 직접 계산해 볼 수도 있습니다.

```python
import torch
from icap_torch import aggregate

gradients = torch.tensor([[1., 0.], [-2., 1.]])
print(aggregate(gradients, anchor=0))  # tensor([1., 1.])
```

## 학습 코드에 적용하기

물리 정보 신경망에서 초기조건을 우선하려면 초기조건 손실을 첫 번째에 놓고 `anchor=0`으로 지정합니다.

```python
from icap_torch import backward

optimizer.zero_grad(set_to_none=True)
backward([initial_loss, boundary_loss, residual_loss], model.parameters(), anchor=0)
optimizer.step()
```

각 손실은 스칼라로 계산하고, 파라미터는 한 장치에서 같은 자료형의 밀집 텐서(`float32` 또는 `float64`)로 사용합니다. `backward`는 결과를 `.grad`에 누적합니다. 투영은 옵티마이저에 전달하기 전의 기울기에 적용되므로, 실제 업데이트 후에는 기준 손실이 커질 수도 있습니다.

## CPU 예제

- [두 작업](examples/two_tasks.py)에서는 그림의 기울기로 SGD를 한 번 적용합니다.
- [지수 감쇠](examples/decay.py)에서는 $u'(t)+u(t)=0$, $u(0)=1$을 학습합니다. `python -m examples.decay`로 실행합니다.

두 예제는 입력을 직접 만듭니다. 테스트는 `python -m unittest discover -s tests`로 실행합니다.
