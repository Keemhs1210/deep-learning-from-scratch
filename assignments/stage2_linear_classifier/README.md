# Stage 2 — 선형 분류기 (SVM / Softmax)

## 학습 목표
**loss → analytic gradient → SGD 업데이트**의 한 사이클을 손으로 완성한다.
naive(루프) 버전으로 미분을 이해한 뒤, 같은 것을 **벡터화**하고 수치 gradient로 검증한다.

## 대응 강의
CS231n Assignment 1 — Multiclass SVM, Softmax classifier.

## 핵심 개념 (C++ 직관)
- loss는 스칼라, gradient `dW`는 W와 **똑같은 shape**. "각 가중치를 조금 흔들면 loss가 얼마나 변하나"의 지도다.
- SGD는 `W -= lr * dW`. 제어 루프의 음의 피드백과 같다 — 에러의 기울기 반대로 한 걸음.
- naive와 vectorized는 *같은 loss, 같은 dW*를 내야 한다. 벡터화는 결과가 아니라 속도만 바꾼다.

## 풀이 순서
1. `svm.py`
   - `svm_loss_naive` — 루프로 margin과 gradient를 직접. 미분의 출처를 눈으로.
   - `svm_loss_vectorized` — 같은 결과, 루프 제거.
2. `softmax.py`
   - `softmax_loss_naive` → `softmax_loss_vectorized` — 수치 안정 softmax + cross-entropy.
3. `linear_classifier.py`
   - `LinearClassifier.train` — 미니배치 SGD 루프 (loss history 기록).
   - `predict`, 그리고 손실함수를 갈아끼우는 `SVM` / `Softmax` 서브클래스.

## 테스트 실행
```powershell
pytest assignments/stage2_linear_classifier -v
```
- naive ↔ vectorized **일치** 검증
- analytic gradient ↔ **수치 gradient** 일치 (`common/gradient_check.py`)
- SGD 한 번 돌렸을 때 loss가 **감소**하는지 (sanity)

## 막히면
- gradient가 수치값과 안 맞으면, 보통 reg(정규화) 항의 미분이나 정답 클래스 처리에서 부호/인덱싱 실수다.
- softmax는 반드시 행별 max를 빼고 시작 (Stage 0 `softmax_rows` 복습).
- 막힐 때 W를 (D, C) 작은 크기로 두고 한 샘플만 손으로 따라가 봐라.
