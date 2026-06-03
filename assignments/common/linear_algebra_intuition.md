# 선형대수 직관 치트시트 — 딥러닝에서 실제로 쓰는 것만

C++/임베디드 직관 위에 얹는 "행렬을 보는 눈". 각 Stage 스켈레톤의 행렬곱 주석이
이 문서를 가리킨다. 공식 암기가 아니라 **shape와 의미를 그림으로 떠올리는 것**이 목표다.

표기: 대문자 = 행렬, 소문자 = 벡터. `A @ B` = 행렬곱, `A.T` = 전치(transpose).
`x ⊗ y` = 외적(outer product), `x · y` = 내적(dot product).

---

## 1. 행렬곱 = 선형사상(linear map)

`scores = X @ W` 에서 `X:(N,D)`, `W:(D,C)`, `scores:(N,C)`.

- **열 관점**: W 의 각 열 `w_c (D,)` 는 입력공간의 한 '방향'(클래스 c 의 detector).
  `scores[i, c] = X[i] · w_c` = 입력 `X[i]` 를 그 방향에 **투영**한 양 = "얼마나 닮았나".
- **사상 관점**: `W` 는 D차원 입력을 C차원 점수공간으로 보내는 함수. `X @ W` 는 N개 입력을
  한꺼번에 통과시킨 것.
- C++ 직관: D개의 MAC(곱-누산)을 C번, 그걸 N개 입력에 대해. 삼중 루프를 GEMM 한 방으로.

> shape 규칙: `(N,D)@(D,C)=(N,C)`. 가운데 D가 '맞닿아 사라진다'. 안 맞으면 그 자리에서 에러.

---

## 2. 내적 = 유사도/투영, 그리고 거리

- `a · b = |a||b|cos θ`. 같은 방향이면 크고, 직교면 0. **유사도 측정기**.
- 유클리드 거리는 내적으로 분해된다(루프 없이 거리행렬을 만드는 비결):
  ```
  ||a - b||^2 = a·a - 2 (a·b) + b·b
  ```
  여기서 교차항 `a·b` 를 모든 쌍에 대해 한 번에 = `A @ B.T`.
  (Stage 0 `pairwise_sq_dist`, Stage 1 `compute_distances_no_loops` 가 바로 이것.)

---

## 3. 전치행렬 A.T = 역방향 사상(adjoint)

backward 에서 gradient 를 '되돌릴' 때 항상 transpose 가 등장하는 이유:

- forward 가 `out = A @ W` (입력공간 → 출력공간) 라면,
- 출력공간의 오차 `dout` 를 입력공간으로 되돌리는 것은 `dA = dout @ W.T`.
- `W.T` 는 W 가 한 사상의 '거울상'. 점수공간에서 생긴 오차 신호를 입력공간의 좌표로 번역한다.

> 기억법: **"앞으로 갈 땐 W, 뒤로 올 땐 W.T"**. shape도 그래야 맞는다
> (`dout:(N,C)`, `W.T:(C,D)` → `dA:(N,D)` = 입력과 같은 shape).

---

## 4. 가중치 gradient = 외적의 합 (rank-1 업데이트 누적)

`dW = A.T @ dout` 에서 `A:(N,D)`, `dout:(N,C)` → `dW:(D,C)`.

- 이 한 줄은 사실 **샘플별 외적을 전부 더한 것**이다:
  ```
  dW = sum_i  a_i ⊗ g_i        (a_i = A[i] (D,),  g_i = dout[i] (C,))
  ```
- 외적 `a_i ⊗ g_i` 는 (D,C) 짜리 rank-1 행렬 = "샘플 i 가 W 에 주는 보정 한 장".
- 배치 전체의 보정을 행렬곱이 한 번에 합산한다.
- C++ 직관: `for i: dW += outer(a_i, g_i)` 누산 루프를 `A.T @ dout` GEMM 으로 접은 것.

> 그래서 SVM 의 `X.T @ mask`, Softmax 의 `X.T @ dscores`, NN 의 `h.T @ dscores`, `X.T @ dh_in`
> 이 전부 **같은 패턴**이다. 한 번 이해하면 모든 layer 의 weight gradient 가 똑같이 보인다.

---

## 5. bias gradient = 배치 축 합산

`out = A @ W + b` 에서 `b:(C,)` 는 모든 행(샘플)에 똑같이 더해졌다(브로드캐스팅).
그래서 `db = dout.sum(axis=0)` (N개 샘플의 기여를 합). "더하기로 퍼졌으니 미분은 합으로 모인다."

---

## 6. 브로드캐스팅 = 복사 없는 차원 정렬

`(N,C) - (N,1)`, `(N,D) - (D,)` 처럼 shape가 다른데도 연산이 되는 것.
- 규칙: 뒤 축부터 맞춰보며 '1이거나 같으면' OK. 1인 축은 stride 0으로 가상 복제.
- 딥러닝에서 거의 항상: **행별/열별 통계(max, sum, mean)를 `keepdims=True`로 (N,1)/(1,C)로 유지**한 뒤
  원본에서 빼거나 나눈다. keepdims 를 빠뜨려 (N,)이 되면 축이 틀어져 조용히 틀린 답이 나온다(최다 버그).

---

## 한 장 요약 (layer 하나의 forward/backward)

```
forward :  out = A @ W + b
backward:  dA = dout @ W.T          # (3) 역방향 사상
           dW = A.T @ dout          # (4) 외적의 합
           db = dout.sum(axis=0)    # (5) 배치 축 합산
```
이 네 줄이 Stage 4 `affine_forward/backward` 이고, PyTorch `nn.Linear` + autograd 가
"대신 해주는" 정확히 그 계산이다. Stage 3까지 손으로 짜두면 그 다음은 전부 이 패턴의 반복이다.
