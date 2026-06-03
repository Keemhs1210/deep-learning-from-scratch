"""Stage 0 — NumPy 워밍업 스켈레톤.

규칙
----
- NumPy만 사용한다. torch/tensorflow import 금지.
- 함수 본문에는 '길라잡이 주석 + # TODO + raise NotImplementedError'만 둔다.
  (정답 코드는 직접 채운다. 아래 주석은 '무엇을/왜' 하는지의 지도일 뿐 '어떻게'의 답은 아니다.)
- 브로드캐스팅으로 풀 수 있는 곳에 for 루프를 쓰지 마라.

이 파일을 읽는 법
----------------
각 함수는 세 부분으로 되어 있다:
  1) docstring — 개념/수학/입출력 shape/C++ 직관.
  2) ── 길라잡이 ── 블록 — 번호순으로 따라갈 작업 단계 + 흔한 실수.
  3) # TODO — 네가 코드를 채울 자리.

shape 표기 약속: (N, D) = N개 샘플 × D차원. 주석의 화살표 '→'는 shape 변화를 뜻한다.

C++ 직관 (전체 공통)
-------------------
- np.ndarray = 연속 메모리 블록 + shape/stride 메타데이터. reshape는 보통 메모리 복사 없이
  '해석(stride)'만 바꾼다(연속일 때). 그래서 싸다.
- 브로드캐스팅 = 복사 없이 stride를 0으로 둔 '가상 확장'. (3,1)과 (1,4)를 더하면
  하드웨어가 데이터를 복제하지 않고도 (3,4)처럼 순회한다.
- axis 인자 = "어느 축을 따라 접을(reduce) 것인가". axis=0은 행을 가로질러(열별 결과),
  axis=1은 열을 가로질러(행별 결과). 헷갈리면 결과 shape를 먼저 그려봐라.
"""
import numpy as np


def relu(x: np.ndarray) -> np.ndarray:
    """ReLU 활성화. element-wise max(0, x).

    개념: 신경망의 비선형성. 음수 신호는 차단(0), 양수는 그대로 통과시키는 '반파 정류기'.
    C++ 직관: `out[i] = x[i] > 0 ? x[i] : 0;` 를 모든 원소에 SIMD로 한 번에 적용하는 것.

    Args:
        x: 임의 shape의 실수 배열.
    Returns:
        x와 같은 shape. 음수는 0, 0 이상은 그대로.
    """
    # ── 길라잡이 ─────────────────────────────────────────────────────────
    # 1) 루프로 원소를 하나씩 돌 필요가 없다. "0과 x를 원소별로 비교해 큰 값"을
    #    내주는 NumPy 함수가 있다. (np.maximum 과 np.max 는 전혀 다르다 — 2)번 참고)
    # 2) 흔한 실수: np.max(x, axis=0) 은 축을 접는 'reduction'이라 shape가 줄어든다.
    #    우리가 원하는 건 shape를 보존하는 'element-wise' 연산이다. 어느 함수가 맞을까?
    # 3) 입력 shape를 그대로 보존해 반환해야 한다. (N,) 든 (N, D) 든 동일 로직.
    # TODO: 위 길라잡이대로 한 줄로 구현.
    raise NotImplementedError


def sigmoid(x: np.ndarray) -> np.ndarray:
    """로지스틱 시그모이드. 1 / (1 + exp(-x)).

    개념: 실수를 (0, 1) 확률처럼 짓누르는 S자 곡선. sigmoid(0)=0.5, 큰 양수→1, 큰 음수→0.
    C++ 직관: exp 는 발산하기 쉬운 함수다. float 범위를 넘기면 inf 가 나오고 그 뒤 계산이
              전부 NaN 으로 오염된다(임베디드에서 센서값 overflow 가 시스템을 망치듯).

    Args:
        x: 임의 shape의 실수 배열.
    Returns:
        x와 같은 shape, 값 범위 (0, 1).
    """
    # ── 길라잡이 ─────────────────────────────────────────────────────────
    # 1) 정의 그대로 1/(1+exp(-x)) 를 쓰면, x 가 큰 음수일 때 exp(-x) 가 폭발해 overflow.
    #    예: x = -1000 이면 exp(1000) = inf. 테스트 test_sigmoid_..._stable 가 이걸 잡는다.
    # 2) 해결 아이디어(정답 아님, 방향): x 의 부호에 따라 두 가지 동치 식 중 안전한 쪽을 쓴다.
    #       x >= 0 :  1 / (1 + exp(-x))            (exp 인자가 음수 → 안전)
    #       x <  0 :  exp(x) / (1 + exp(x))        (exp 인자가 음수 → 안전)
    #    np.where 로 두 경우를 원소별로 골라 합칠 수 있다. (양쪽을 다 계산하면 경고가 날 수 있으니
    #    np.clip 으로 인자 범위를 막는 더 단순한 방법도 허용 — 어떤 trade-off 인지 생각해봐라.)
    # 3) 검산: sigmoid(0)=0.5, sigmoid(-a)=1-sigmoid(a) 대칭성이 성립해야 한다.
    # TODO
    raise NotImplementedError


def add_bias_column(X: np.ndarray) -> np.ndarray:
    """디자인 행렬 오른쪽에 1로 채운 bias 열을 붙인다.

    개념(왜?): 선형 모델 score = X·W + b 에서 b 를 따로 두지 않고, X 에 '항상 1인 열'을
               더하면 b 가 W 의 한 행으로 흡수된다 → score = [X | 1]·[W ; b]. Stage 2에서 씀.
    C++ 직관: 구조체에 필드 하나 더 붙여 분기(b 덧셈)를 없애는 것. 메모리 레이아웃을 바꿔 코드를 단순화.

    Args:
        X: shape (N, D). N개 샘플, D차원 feature.
    Returns:
        shape (N, D+1). 마지막 열이 전부 1.0.
    """
    # ── 길라잡이 ─────────────────────────────────────────────────────────
    # 1) N 은 X.shape[0] 으로 얻는다. 길이 N 짜리 '1로 채운 열'을 만든다 → np.ones.
    #    주의: 1차원 (N,) 가 아니라 2차원 (N, 1) 이어야 옆으로 붙일 수 있다. (reshape/newaxis)
    # 2) 두 배열을 '가로로(열 방향)' 잇는다 → np.hstack 또는 np.concatenate(axis=?).
    #    axis 를 잘못 주면 위아래로 붙어 shape 가 (N+1, D)가 된다. 결과가 (N, D+1)인지 확인.
    # 3) 흔한 실수: dtype. X 가 정수면 1 도 정수가 되어 이후 표준화에서 깨질 수 있다. float 유지.
    # TODO
    raise NotImplementedError


def standardize(X: np.ndarray) -> np.ndarray:
    """열(feature)별로 평균 0, 표준편차 1로 정규화.

    개념(왜?): feature마다 스케일이 다르면(예: 나이 0~100 vs 픽셀 0~255) gradient가
               큰 스케일 쪽에 휘둘린다. 표준화는 모든 축을 같은 출발선에 세운다.
    C++ 직관: 센서 채널마다 단위가 다른 걸 정규화해 같은 ADC 스케일로 맞추는 캘리브레이션.

    Args:
        X: shape (N, D).
    Returns:
        shape (N, D). 각 열 j에 대해 (X[:,j] - mean_j) / std_j.
        std가 0인 열(상수 feature)은 0으로 나누지 않도록 작은 eps를 더한다.
    """
    # ── 길라잡이 ─────────────────────────────────────────────────────────
    # 1) "열별" 통계가 핵심. 각 feature(열)의 평균/표준편차를 구하려면 '행을 가로질러' 접는다
    #    → axis=0. 결과는 길이 D 의 벡터다.  mean: (D,), std: (D,).
    # 2) 브로드캐스팅: (N, D) - (D,) 는 자동으로 (N, D) - (1, D) 로 맞춰져 열마다 빠진다.
    #    (만약 keepdims=True 로 (1, D)를 유지하면 의도가 더 명확해진다.)
    # 3) 0으로 나누기 방지: std 에 작은 eps(예: 1e-8)를 더한다. test_..._constant_column 이 검사.
    # 4) 검산: 결과의 mean(axis=0) ≈ 0, std(axis=0) ≈ 1.
    # TODO
    raise NotImplementedError


def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    """정수 레이블을 one-hot 행렬로.

    개념(왜?): softmax cross-entropy에서 정답을 '확률분포'로 표현하려면 정답 클래스만 1인
               벡터가 필요하다. 레이블 2 (C=4) → [0,0,1,0].
    C++ 직관: 인덱스를 비트마스크로 펼치는 것. 정수 하나 → one-hot 한 행.

    Args:
        y: shape (N,), 값은 0..num_classes-1 정수.
        num_classes: 클래스 수 C.
    Returns:
        shape (N, C). 각 행은 정답 인덱스만 1.0, 나머지 0.0.
    """
    # ── 길라잡이 ─────────────────────────────────────────────────────────
    # 1) 먼저 (N, C) 영행렬을 만든다 → np.zeros. (dtype float 권장)
    # 2) "각 행 i 의 y[i]번째 칸에 1을 꽂는다"를 루프 없이 하는 게 핵심.
    #    NumPy의 advanced(fancy) indexing: 행 인덱스 배열과 열 인덱스 배열을 동시에 주면
    #    (행, 열) 쌍마다 접근한다. 행 인덱스는 0..N-1 (np.arange(N)), 열 인덱스는 y.
    #       Z[행배열, 열배열] = 1.0
    # 3) 흔한 실수: y 가 float 면 인덱싱에서 에러. 정수형인지 확인(astype(int)).
    # 4) 검산: 각 행의 합이 정확히 1 이어야 한다.
    # TODO
    raise NotImplementedError


def softmax_rows(scores: np.ndarray) -> np.ndarray:
    """행(row)별 softmax 확률.

    개념: 임의 실수 score 벡터를 합이 1인 확률분포로. exp 로 양수화 후 정규화.
    수치 안정성(가장 중요): exp 는 쉽게 overflow 한다(예: exp(1000)=inf). 각 행에서
        '그 행의 최댓값'을 빼고 exp 하면 결과는 수학적으로 동일하지만 안전해진다.
        (softmax는 입력에 상수를 더해도 불변 → max 를 빼도 답이 안 바뀐다.)
    C++ 직관: 고정소수점에서 누적 전에 스케일을 낮춰 overflow 를 막는 트릭과 같다.

    Args:
        scores: shape (N, C). N개 샘플의 클래스별 raw score(logit).
    Returns:
        shape (N, C). 각 행이 합 1인 확률 분포.
    """
    # ── 길라잡이 ─────────────────────────────────────────────────────────
    # 1) 행별 최댓값을 구한다 → scores.max(axis=1, keepdims=True). shape (N, 1).
    #    keepdims=True 가 중요: (N,1) 이라야 (N,C) 에서 브로드캐스팅으로 빠진다.
    #    keepdims 없이 (N,) 이면 브로드캐스팅 방향이 틀어져 엉뚱한 결과가 난다(흔한 버그).
    # 2) shifted = scores - rowmax  → 그 다음 np.exp.
    # 3) 행별 합으로 나눈다 → exp.sum(axis=1, keepdims=True) 로 (N,1), 그걸로 나눈다.
    # 4) 검산: 모든 원소 > 0, 각 행 합 == 1, 큰 입력(예: 1000대)에서도 NaN/inf 없어야.
    # TODO
    raise NotImplementedError


def pairwise_sq_dist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """두 점 집합 사이의 제곱 유클리드 거리 행렬 — 루프 없이.

    개념: Stage 1 kNN의 핵심 빌딩블록. 모든 (A[i], B[j]) 쌍의 거리를 한 번에.
    수학 트릭(왜 루프가 필요 없나):
        ||a - b||^2 = a·a - 2 a·b + b·b
        → 교차항 a·b 는 행렬 곱 A @ B.T 한 번으로 모든 쌍이 동시에 나온다.
    C++ 직관: 이중 루프(O(M·N·D) 스칼라 연산)를 하나의 GEMM(행렬 곱) 커널 호출로 바꾸는 것.
              같은 계산량이지만 BLAS가 캐시/SIMD로 수십 배 빠르게 처리한다.

    Args:
        A: shape (M, D).
        B: shape (N, D).
    Returns:
        D2: shape (M, N). D2[i, j] = sum_k (A[i,k] - B[j,k])**2.  (제곱 거리, sqrt 안 함)
    Constraint:
        명시적 for 루프 금지. 수치 오차로 음수가 나올 수 있으니 0 이상으로 clip 하라.
    """
    # ── 길라잡이 ─────────────────────────────────────────────────────────
    # 1) a·a 항: A 각 행의 제곱합 → (A**2).sum(axis=1) → shape (M,). 이걸 (M, 1) 로 만든다.
    # 2) b·b 항: 같은 방식으로 B → shape (N,). 이건 (1, N) 로 둔다.
    # 3) 교차항 -2 a·b: A @ B.T → shape (M, N).
    # 4) 셋을 더한다: (M,1) + (M,N) + (1,N) → 브로드캐스팅으로 (M, N). 세 항의 shape를 맞추는 게 포인트.
    #    종이에 (M,1), (M,N), (1,N) 를 그려놓고 어떻게 (M,N)으로 합쳐지는지 먼저 그려봐라.
    # 5) 음수 clip: 부동소수 오차로 -1e-12 같은 값이 나올 수 있다 → np.maximum(D2, 0).
    #    (Stage 1에서 여기에 sqrt를 씌우면 실제 거리. 음수를 안 막으면 sqrt에서 NaN.)
    # 6) 검산: pairwise_sq_dist(A, A) 의 대각선은 0 이어야 한다(자기 자신과의 거리).
    # TODO
    raise NotImplementedError
