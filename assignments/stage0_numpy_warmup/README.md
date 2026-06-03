# Stage 0 — NumPy 워밍업

## 학습 목표
`for` 루프 대신 **벡터화/브로드캐스팅**으로 생각하기. shape를 머릿속에서 추적하는 감각 키우기.
(C++ 직관: 배열은 연속 메모리 블록, 브로드캐스팅은 "복사 없이 stride를 0으로 둔 가상 확장"이다.)

## 대응 강의
pythonic 기초 / CS231n 사전 준비 (Python+NumPy tutorial).

## 풀이 순서
`warmup.py`를 위에서 아래로 채운다. 의존 관계 순:
1. `relu`, `sigmoid` — element-wise. 브로드캐스팅 감 잡기.
2. `add_bias_column` — shape 조작 (N,D) → (N,D+1).
3. `standardize` — axis 지정 reduction + 브로드캐스팅.
4. `one_hot` — fancy indexing.
5. `softmax_rows` — 수치 안정성(max 빼기) + axis별 정규화.
6. `pairwise_sq_dist` — **루프 없이** 거리 행렬. Stage 1 kNN의 핵심 빌딩블록.

## 테스트 실행
```powershell
pytest assignments/stage0_numpy_warmup -v
```
처음엔 전부 `NotImplementedError`로 실패한다. 하나씩 채워 초록불로 바꿔라.

## 막히면
- shape가 안 맞으면 `print(x.shape)` 먼저. 에러의 90%는 shape 불일치다.
- 루프를 쓰고 싶어지면: "이 연산을 행렬 곱이나 브로드캐스팅으로 바꿀 수 있나?" 자문.
- `pairwise_sq_dist`는 `(a-b)^2 = a^2 - 2ab + b^2` 전개가 힌트다 (정답 아님, 방향만).
