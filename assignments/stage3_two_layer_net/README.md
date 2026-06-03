# Stage 3 — 2-layer Neural Network (역전파 직접 구현)

## 학습 목표
**비선형(ReLU) 은닉층 1개**를 가진 신경망의 forward와 **backpropagation을 손으로 유도**한다.
이게 Karpathy micrograd가 보여주는 "autograd가 대신 해주는 그 미분"의 정체다.

## 대응 강의
CS231n Assignment 1 — Two-Layer Neural Network /
Karpathy "Neural Networks: Zero to Hero" (micrograd).

## 구조
```
입력 X (N, D)
  └ affine1:  h_in  = X @ W1 + b1        (N, H)
  └ ReLU:     h     = max(0, h_in)        (N, H)
  └ affine2:  scores = h @ W2 + b2        (N, C)
  └ softmax cross-entropy loss
역전파: loss로부터 dW2, db2, dW1, db1 을 chain rule로 거슬러 올라간다.
```

## C++ 직관
backprop은 **함수 합성의 미분을 역방향으로 전파**하는 것. 각 노드는
"내 출력의 gradient(upstream)를 받아 → 내 입력의 gradient를 계산해 아래로 넘김"만 한다.
local Jacobian × upstream = downstream. ReLU의 backward가 왜 "양수였던 곳만 1로 마스킹"인지 직접 확인하라.

## 풀이 순서
`two_layer_net.py`의 `TwoLayerNet`:
1. `__init__` — 작은 난수로 W 초기화, b는 0.
2. `loss(X, y, reg)` — forward로 scores·loss 계산, **y가 주어지면** grads dict까지.
   - 중간 변수(h_in, h)를 명시적으로 들고 있어야 backward가 쉽다. breakpoint 친화적으로 풀어써라.
3. `train` — SGD 루프 (Stage 2와 같은 골격, 이제 grads가 4개).
4. `predict`.

## 테스트 실행
```powershell
pytest assignments/stage3_two_layer_net -v
```
- `loss(X)` (y 없음) → scores만, shape (N, C)
- analytic grads ↔ **수치 gradient** 일치 (W1,b1,W2,b2 각각)
- 작은 데이터에 **과적합**시켜 loss가 0 근처로 가는지 (backward가 맞다는 강력한 신호)

## 막히면
- 한 층씩 검증하라. 먼저 forward의 scores shape부터.
- grad가 안 맞으면 보통 ReLU 마스크, 또는 affine의 `db = sum over batch` 축 실수.
- reg 미분을 두 W 모두에 더했는지 확인.
- 막판 힌트가 필요하면 "affine_backward만 따로 떼서 검증하고 싶다"고 코치에게 말해라 — Stage 4가 바로 그 모듈화다.
