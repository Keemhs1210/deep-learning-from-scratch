# Stage 1 — kNN 분류기 + 데이터 분할

## 학습 목표
학습이 없는(non-parametric) 분류기 kNN을 손으로 구현하며 **거리 계산의 벡터화**와
**train/val/test 분할 + 하이퍼파라미터(k) 검증** 파이프라인을 익힌다.

## 대응 강의
CS231n Assignment 1 — k-Nearest Neighbor.

## 왜 이걸 먼저?
kNN은 "학습=데이터 통째로 저장, 예측=전부와 비교"라 알고리즘이 단순하다.
그래서 ML의 진짜 뼈대인 **데이터 파이프라인과 검증 프로토콜**에 집중할 수 있다.
또 거리 행렬 벡터화(Stage 0의 `pairwise_sq_dist`)가 그대로 쓰인다.

## 풀이 순서
1. `data_utils.py`
   - `train_val_test_split` — 셔플 후 비율대로 분할. **test는 절대 훔쳐보지 않는다.**
2. `knn.py` (의존 순)
   - `compute_distances_two_loops` — 가장 직관적. 정답 기준선.
   - `compute_distances_one_loop` — 한 축만 브로드캐스팅.
   - `compute_distances_no_loops` — 완전 벡터화. 셋이 같은 결과여야 한다.
   - `predict_labels` — k개 최근접 이웃의 다수결.
   - `KNearestNeighbor` — 위 함수들을 묶는 얇은 class.

## 테스트 실행
```powershell
pytest assignments/stage1_knn -v
```
세 가지 거리 구현이 **서로 일치**하는지, k 다수결이 맞는지 검증한다.

## 막히면
- 세 거리 구현은 *반드시 같은 행렬*을 내야 한다. 디버깅 시 작은 입력으로 셋을 나란히 출력.
- `no_loops`는 Stage 0 `pairwise_sq_dist`와 같은 전개를 쓴다.
- 다수결 동점(tie)은 어떻게 깰지 docstring 규칙을 보라.
