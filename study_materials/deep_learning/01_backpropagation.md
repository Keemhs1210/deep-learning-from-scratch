# 01. 역전파 (Backpropagation) — 학습의 엔진

## 한 줄
연쇄법칙(chain rule)을 **계산그래프의 역방향**으로 한 번 훑어, 모든 파라미터의 gradient를
효율적으로(순전파와 같은 차수의 비용으로) 구하는 알고리즘. PyTorch `autograd`가 자동화하는 그것.

## 직관
신경망 = 단순 함수들의 합성 `loss = fₙ(…f₂(f₁(x)))`.
- **forward**: 입력→출력으로 값을 흘리며 각 노드의 출력과 backward에 필요한 중간값(cache)을 저장.
- **backward**: 출력의 gradient(upstream)를 받아, 각 노드가 "내 입력에 대한 gradient"로 변환해 아래로 넘김.
  - 각 노드가 아는 건 **local gradient(자기 입출력 편미분)** 뿐. `downstream = local × upstream` (chain rule).
- C++ 직관: 함수 콜스택을 거꾸로 풀며(unwind) 각 프레임에서 미분 기여를 누적하는 것. 한 번의 역방향 순회.

## 표준 backward 패턴 (외우면 끝)
선형층 `out = A @ W + b` 한 장에 대해:
```
dA = dout @ W.T          # 입력으로 (전치 = 역방향 사상)
dW = A.T @ dout          # 가중치로 (외적의 합 = rank-1 누적)
db = dout.sum(axis=0)    # 편향으로 (배치 축 합산)
```
ReLU: `dx = dout * (x > 0)` (양수였던 곳만 통과).
Softmax+CrossEntropy: `dscores = (p − onehot(y)) / N` ("예측 − 정답").
→ 자세한 선형대수 근거는 `assignments/common/linear_algebra_intuition.md`.

## 왜 효율적인가
gradient를 정의대로 수치미분하면 파라미터 개수만큼 forward를 다시 돌려야 한다(수백만 배).
역전파는 forward 1번 + backward 1번으로 **모든** gradient를 동시에. 이게 딥러닝을 가능케 한 핵심.

## 검증: gradient check
직접 짠 backward는 반드시 **수치 gradient**와 대조하라(`(f(x+h)−f(x−h))/2h`).
`assignments/common/gradient_check.py`가 그 도구. rel_error < 1e-5면 통과.

## 자율주행 연결
- perception/prediction 네트워크 학습의 모든 것이 역전파로 굴러간다.
- 직접 손으로 짜보면 학습이 안 될 때(gradient 폭발/소멸, NaN) **어디서 신호가 죽는지** 디버깅 가능.

## 흔한 오해 / 체크
- backward에는 forward의 cache가 필요 → forward에서 무엇을 저장할지가 설계의 절반.
- gradient는 **누적**(`+=`)이 기본. 재사용된 변수(가중치 공유, conv 커널)는 여러 경로 gradient 합산.
- 학습 전 `grad = 0` 초기화(PyTorch의 `zero_grad`). 안 하면 이전 step gradient가 섞인다.

## 짝 실습
`assignments/stage3_two_layer_net` (역전파 직접 구현) → 이후 `stage4_modular_nets`(layer별 fwd/bwd 분리).
미니 autograd가 궁금하면 Karpathy micrograd.

## 더 볼 것
CS231n "Backprop" 강의·노트 / Karpathy "Neural Networks: Zero to Hero" Ep.1.
