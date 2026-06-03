"""Stage 1 — k-Nearest Neighbor 스켈레톤. NumPy만 사용한다.

세 가지 거리 구현(two_loops / one_loop / no_loops)은 *동일한 거리 행렬*을 내야 한다.
점점 벡터화 수준을 올리며 같은 결과를 유지하는 게 이 과제의 핵심 훈련이다.
(two_loops 를 먼저 정확히 만든 뒤, 그걸 '정답지'로 삼아 one_loop·no_loops 를 검증하라.)

본문에는 길라잡이 주석 + # TODO + raise NotImplementedError 만 둔다.
"""
import numpy as np


def compute_distances_two_loops(X: np.ndarray, X_train: np.ndarray) -> np.ndarray:
    """L2 거리 행렬 — 이중 루프 (가장 직관적, 정답 기준선).

    개념: kNN의 '학습'은 데이터 저장뿐. 모든 일은 예측 때 '테스트 점 ↔ 모든 학습 점' 거리에서 벌어진다.
    C++ 직관: 가장 솔직한 O(num_test · num_train · D) 삼중 루프. 느리지만 의미가 100% 명확.
              이걸 기준선(reference)으로 두고 아래 벡터화 버전이 같은 값을 내는지 비교한다.

    Args:
        X:       shape (num_test, D). 테스트 샘플.
        X_train: shape (num_train, D). 학습 샘플(저장된 전체).
    Returns:
        dists: shape (num_test, num_train).
               dists[i, j] = ||X[i] - X_train[j]||_2  (제곱 아님, 실제 유클리드 거리).
    """
    # ── 길라잡이 ─────────────────────────────────────────────────────────
    # 1) 결과 그릇을 먼저 만든다: dists = np.zeros((num_test, num_train)).
    # 2) i in range(num_test), j in range(num_train) 이중 루프.
    #    각 칸: 두 벡터 차의 L2 norm → np.sqrt(np.sum((X[i]-X_train[j])**2)) 또는 np.linalg.norm.
    # 3) 이 단계에선 벡터화/속도는 신경 쓰지 마라. '정확함'이 목표다.
    # TODO
    raise NotImplementedError


def compute_distances_one_loop(X: np.ndarray, X_train: np.ndarray) -> np.ndarray:
    """L2 거리 행렬 — 단일 루프 (테스트 샘플마다 브로드캐스팅).

    아이디어: 테스트 점 하나 X[i] (shape (D,)) 를 X_train (num_train, D) 전체에서 한 번에 빼면
              브로드캐스팅으로 (num_train, D) 차이 행렬이 나온다. 거기서 '행별' norm → (num_train,).

    Args:
        X:       shape (num_test, D).
        X_train: shape (num_train, D).
    Returns:
        dists: shape (num_test, num_train). two_loops와 동일해야 함.
    """
    # ── 길라잡이 ─────────────────────────────────────────────────────────
    # 1) i 루프만 돈다 (j 루프 제거).
    # 2) diff = X_train - X[i]    # (num_train, D) - (D,) → 브로드캐스팅 → (num_train, D)
    # 3) 행별 거리: np.sqrt((diff**2).sum(axis=1)) → shape (num_train,). 이걸 dists[i] 에 넣는다.
    #    포인트: axis=1 (각 학습 점마다 D차원을 접어 하나의 거리로). axis 를 빠뜨리면 스칼라가 된다.
    # 4) 검산: two_loops 결과와 np.allclose 로 일치하는지.
    # TODO
    raise NotImplementedError


def compute_distances_no_loops(X: np.ndarray, X_train: np.ndarray) -> np.ndarray:
    """L2 거리 행렬 — 루프 없음 (완전 벡터화).

    수학 트릭(Stage 0 pairwise_sq_dist 와 동일):
        ||a-b||^2 = a·a - 2 a·b + b·b.  교차항은 X @ X_train.T 한 번으로 모든 쌍이 나온다.
    C++ 직관: 이중 루프를 BLAS GEMM 한 방으로. 같은 계산량, 캐시/SIMD 덕에 수십 배 빠르다.

    Args:
        X:       shape (num_test, D).
        X_train: shape (num_train, D).
    Returns:
        dists: shape (num_test, num_train). 위 둘과 동일해야 함.
    """
    # ── 길라잡이 ─────────────────────────────────────────────────────────
    # 1) test 제곱합: (X**2).sum(axis=1) → (num_test,) → (num_test, 1) 로 둔다.
    # 2) train 제곱합: (X_train**2).sum(axis=1) → (num_train,) → (1, num_train) 로 둔다.
    # 3) 교차항: X @ X_train.T → (num_test, num_train).
    # 4) sq = (1) - 2*(3) + (2)  # (num_test,1) + (num_test,num_train) + (1,num_train) → 브로드캐스팅
    # 5) 음수 clip 필수: 부동소수 오차로 작은 음수가 생기면 sqrt 가 NaN 이 된다 → np.maximum(sq, 0).
    # 6) dists = np.sqrt(clip된 sq). 검산: two_loops 와 np.allclose.
    # TODO
    raise NotImplementedError


def predict_labels(dists: np.ndarray, y_train: np.ndarray, k: int = 1) -> np.ndarray:
    """거리 행렬로부터 k-최근접 이웃 다수결 예측.

    개념: 각 테스트 점에 대해 '가장 가까운 k개 학습 점'의 레이블을 모아 다수결.
    C++ 직관: 부분 정렬(top-k)이면 충분하다. np.argsort 는 전체 정렬(O(n log n))이고
              np.argpartition 은 top-k 만 골라(O(n)) 더 싸다. 우선 argsort 로 정확히 만든 뒤
              여유가 되면 argpartition 으로 바꿔봐라.

    Args:
        dists:   shape (num_test, num_train). compute_distances_* 의 출력.
        y_train: shape (num_train,). 학습 샘플의 정답 레이블.
        k: 이웃 수.
    Returns:
        y_pred: shape (num_test,). 각 테스트 샘플의 예측 레이블.
    """
    # ── 길라잡이 ─────────────────────────────────────────────────────────
    # 1) 결과 그릇: y_pred = np.zeros(num_test, dtype=int).
    # 2) 각 행 i 마다:
    #    a) 가까운 순으로 학습 인덱스 정렬: order = np.argsort(dists[i]) → 앞에서 k개 = 최근접.
    #    b) 그 k개의 레이블: closest = y_train[order[:k]].
    #    c) 최빈값(majority): np.bincount(closest) 가 레이블별 개수를 센다. 그중 최대.
    # 3) 동점(tie) 규칙: 'np.argmax(bincount)' 는 동률일 때 '가장 작은 인덱스'를 돌려준다 →
    #    이게 곧 "더 작은 레이블 값" 규칙과 일치한다(테스트가 이걸 검사). 의도적으로 결정적이게.
    #    주의: bincount 는 음수 레이블/큰 정수에 약하다. 여기 레이블은 0..C-1 정수라 안전.
    # 4) 벡터화는 선택. 우선 행 루프로 정확히 만들고 테스트를 통과시켜라.
    # TODO
    raise NotImplementedError


class KNearestNeighbor:
    """위 함수들을 묶는 얇은 wrapper. 학습=저장, 예측=거리+다수결."""

    def __init__(self) -> None:
        self.X_train = None  # shape (num_train, D)
        self.y_train = None  # shape (num_train,)

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        """kNN의 '학습'은 데이터를 그냥 저장하는 것뿐이다(lazy learner).

        C++ 직관: 여기엔 '계산'이 없다. 포인터를 들고 있는 것과 같다. 모든 비용은 predict 로 미뤄진다.

        Args:
            X: shape (num_train, D).
            y: shape (num_train,).
        """
        # ── 길라잡이 ─────────────────────────────────────────────────────
        # 1) self.X_train = X, self.y_train = y. 끝. (복사가 필요하면 .copy(), 보통은 참조로 충분)
        # TODO
        raise NotImplementedError

    def predict(self, X: np.ndarray, k: int = 1, mode: str = "no_loops") -> np.ndarray:
        """거리 계산 방식을 골라 예측.

        Args:
            X: shape (num_test, D).
            k: 이웃 수.
            mode: "two_loops" | "one_loop" | "no_loops" 중 하나.
        Returns:
            y_pred: shape (num_test,).
        """
        # ── 길라잡이 ─────────────────────────────────────────────────────
        # 1) mode 문자열에 따라 알맞은 compute_distances_* 를 호출해 dists 를 만든다.
        #    (if/elif 로 분기. 잘못된 mode 면 ValueError 를 던지는 게 친절하다.)
        # 2) predict_labels(dists, self.y_train, k) 로 예측 반환.
        # TODO
        raise NotImplementedError
