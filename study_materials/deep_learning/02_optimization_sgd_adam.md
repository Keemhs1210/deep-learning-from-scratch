# 02. 최적화 — SGD · 모멘텀 · RMSProp · Adam

## 한 줄
역전파가 준 gradient로 파라미터를 **어떻게 갱신할지** 정하는 규칙. "기울기 반대로 한 걸음"의
변주들이며, 학습의 안정성과 속도를 좌우한다.

## 직관 (제어 직관 — 네 강점)
gradient = "지금 위치에서 가장 가파른 오르막 방향". 그 **반대로** 가면 loss가 준다.
- **step size(lr)** = 제어 게인. 크면 발산(overshoot), 작으면 거북이.
- **모멘텀** = 관성/적분기. 과거 방향을 누적해 진동을 줄이고 골짜기를 따라 가속.
- **적응 lr(Adam)** = 축마다 게인을 자동 조절. 자주 크게 움직인 축은 보폭을 줄인다.

## 규칙들 (한 step)
```
SGD:        θ ← θ − lr · g
Momentum:   v ← μ·v − lr·g ;        θ ← θ + v          # μ≈0.9, 관성
RMSProp:    s ← ρ·s + (1−ρ)·g² ;    θ ← θ − lr·g/√(s+ε) # 축별 스케일 정규화
Adam:       m ← β₁m + (1−β₁)g       # 1차 모멘트(방향)
            s ← β₂s + (1−β₂)g²      # 2차 모멘트(크기)
            m̂ = m/(1−β₁ᵗ), ŝ = s/(1−β₂ᵗ)   # bias 보정(초기 0 편향 제거)
            θ ← θ − lr · m̂/(√ŝ+ε)
```
기본값: Adam `lr=1e-3, β₁=0.9, β₂=0.999, ε=1e-8`. 잘 모르면 Adam으로 시작.

## learning rate 스케줄
- **warmup**: 초반에 lr을 천천히 올림(초기 불안정 방지, Transformer 필수).
- **decay**: cosine/step decay로 후반에 lr을 줄여 미세 수렴.
- **lr finder**: lr을 지수적으로 키우며 loss 곡선 관찰 → 급강하 구간이 적정.

## 정규화와의 관계
- **weight decay**: 매 step θ를 조금 줄임(L2와 사실상 동치). AdamW는 이를 올바르게 분리한 버전.
- batch size↑ ⇒ gradient 노이즈↓ ⇒ lr 키울 여지. (선형 스케일링 규칙)

## 자율주행 연결
- 대규모 perception 모델 학습 안정화(warmup+cosine이 사실상 표준).
- 온디바이스/연속학습에서 수렴 속도와 메모리(Adam은 파라미터당 상태 2개) trade-off.

## 흔한 오해 / 체크
- Adam이 항상 최고는 아님. 잘 튜닝된 SGD+모멘텀이 일반화는 더 좋을 때도(특히 비전).
- lr이 가장 중요한 하이퍼파라미터. 발산하면 먼저 lr부터 1/10.
- NaN loss = 보통 lr 과대 또는 수치 불안정(softmax/exp). lr↓, gradient clipping 고려.

## 짝 실습
`labs/optimizers.py` — sgd / momentum / rmsprop / adam 업데이트를 동일 인터페이스로 구현,
2D 볼록함수(예: 타원 bowl)에서 수렴 궤적 비교. `assignments/stage2,3` 학습 루프와 연결.

## 더 볼 것
CS231n "Training Neural Networks" / Karpathy Ep. (optimization) / Adam 논문(Kingma 2014).
