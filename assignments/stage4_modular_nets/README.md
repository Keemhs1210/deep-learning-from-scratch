# Stage 4 — 모듈식 레이어 & 깊은 FC net (🚧 stub)

> 아직 스켈레톤 미생성. Stage 3을 끝낸 뒤 "다음 과제 생성해줘"라고 하면 채운다.

## 학습 목표
layer를 **forward/backward 한 쌍의 독립 함수**로 분리해, 레고처럼 쌓아 임의 깊이의
네트워크를 만든다. cache를 통해 backward에 필요한 값을 전달하는 패턴을 익힌다.

## 대응 강의
CS231n Assignment 2 — Fully-Connected Nets, Batch Normalization, Dropout.

## 예정 내용
- `layers.py`: `affine_forward/backward`, `relu_forward/backward`,
  `softmax_loss`, `batchnorm_forward/backward`, `dropout_forward/backward`.
  (각 forward는 `(out, cache)` 반환, backward는 cache로 `dx, dw, db` 계산.)
- `layer_utils.py`: `affine_relu_forward/backward` 같은 sandwich 조합.
- `fc_net.py`: 임의 hidden 층 수를 받는 `FullyConnectedNet` (+ BN/Dropout 옵션).
- `optim.py`: `sgd`, `sgd_momentum`, `rmsprop`, `adam` 업데이트 규칙.
- 셀프테스트: 각 layer backward의 수치 gradient 검증, BN의 train/test 모드,
  Dropout의 기대값 보존, 깊은 net 과적합 sanity.

## 왜 중요한가
Stage 3의 monolithic `loss()`를 부품으로 쪼개는 순간, 이게 바로 PyTorch의
`nn.Module` / `autograd.Function` 구조다. "라이브러리가 이 cache 전달을 대신한다"를 체감한다.
