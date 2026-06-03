# study_materials — 개념 노트 (자율주행 지향)

과제(`assignments/`)가 "직접 구현"이라면, 여기는 그 밑에 깔리는 **개념 레퍼런스**다.
손으로 풀다 막히면 여기서 이론을 확인하고, 개념이 자율주행 어디에 쓰이는지 연결한다.

읽는 사람: C++/임베디드/ROS 배경. 그래서 모든 개념을 **기하/메모리/제어 직관**으로 먼저 설명하고,
그 다음 수식, 마지막에 **자율주행(AD) 연결**을 붙인다.

## 구성
### 선형대수 (`linear_algebra/`)
| 파일 | 주제 | 자율주행 연결 |
|------|------|--------------|
| [01_scalars_vectors.md](linear_algebra/01_scalars_vectors.md) | 스칼라·벡터·노름·내적/외적 | 포즈, 속도, 센서 벡터 |
| [02_matrices_linear_maps.md](linear_algebra/02_matrices_linear_maps.md) | 행렬=선형사상, rank, 고유값 | 회전행렬, 좌표변환(TF) |
| [03_LU_decomposition.md](linear_algebra/03_LU_decomposition.md) | LU 분해, 선형系 풀이 | 칼만필터, 최적화 내부 |
| [04_QR_decomposition.md](linear_algebra/04_QR_decomposition.md) | QR 분해, 최소제곱 | 캘리브레이션, 곡선 적합 |
| [05_SVD.md](linear_algebra/05_SVD.md) | SVD, PCA, 의사역행렬 | 포인트클라우드 정합(ICP), 차원축소 |

### 딥러닝 (`deep_learning/`)
| 파일 | 주제 | 자율주행 연결 |
|------|------|--------------|
| [01_backpropagation.md](deep_learning/01_backpropagation.md) | 역전파, 계산그래프, autograd | 모든 학습의 엔진 |
| [02_optimization_sgd_adam.md](deep_learning/02_optimization_sgd_adam.md) | SGD·모멘텀·Adam, lr 스케줄 | 학습 안정화·수렴 |
| [03_cnn.md](deep_learning/03_cnn.md) | 합성곱, 풀링, 수용영역 | 카메라 perception, 세그멘테이션 |
| [04_transformer.md](deep_learning/04_transformer.md) | self-attention, 인코더/디코더 | BEV 융합, 궤적 예측 |
| [05_diffusion.md](deep_learning/05_diffusion.md) | 확산 모델(DDPM), score matching | 궤적/행동 생성, 플래닝 |
| [06_self_supervised.md](deep_learning/06_self_supervised.md) | SimCLR·DINO, 대조 학습 | 레이블 없는 주행데이터 사전학습 |

## 짝 실습 (labs) — 개념을 직접 구현
개념 노트마다 빈칸 채우기 스켈레톤이 붙는다(과제와 같은 스타일, 정답 코드 없음).
```powershell
pytest study_materials/linear_algebra/labs    # vector_ops, lu, qr, svd_pca
pytest study_materials/deep_learning/labs      # optimizers, attention
```
| lab | 구현할 것 | 개념 |
|-----|-----------|------|
| `linear_algebra/labs/vector_ops.py` | 노름·정규화·코사인유사도·외적·투영 | 01 |
| `linear_algebra/labs/lu.py` | 부분피벗 LU + 전진/후진 대입 solve | 03 |
| `linear_algebra/labs/qr.py` | (Modified) Gram-Schmidt QR + 최소제곱 | 04 |
| `linear_algebra/labs/svd_pca.py` | PCA·의사역행렬·Kabsch(ICP) 회전 | 05 |
| `deep_learning/labs/optimizers.py` | SGD·모멘텀·RMSProp·Adam | 02 |
| `deep_learning/labs/attention.py` | scaled dot-product attention + causal mask | 04 |
| `deep_learning/labs/ddpm.py` | 확산 스케줄·forward·reverse 샘플링 | 05 |
| `deep_learning/labs/simclr.py` | NT-Xent(InfoNCE) 대조 손실 | 06 |
> 검증은 `np.linalg`(LU/QR/SVD)를 정답지(oracle)로 비교 — 답을 노출하지 않고 성질만 본다.
> 역전파·CNN·Transformer 블록의 본격 구현은 `assignments/`의 Stage 3·5·7에 있다.

## 권장 학습 경로
1. 선형대수 01→02 (벡터·행렬 직관) → **assignments Stage 0~2** 병행.
2. 03~05(LU/QR/SVD)는 필요할 때 참조 (Stage 1 kNN·Stage 2 최소제곱 감각).
3. 딥러닝 01(역전파) → **assignments Stage 3** 와 함께 보면 "autograd가 이걸 대신하는구나" 체감.
4. 02(최적화) → Stage 2~3 학습 루프.
5. 03(CNN) → Stage 5, 04(Transformer) → Stage 7.
6. 05(Diffusion)는 자율주행 플래닝/생성으로 가는 확장 트랙.

## 자율주행으로 가는 큰 그림
```
[센서] 카메라/LiDAR/Radar/IMU
   │   ← 선형대수: 좌표변환(TF), 캘리브레이션(QR 최소제곱), 정합(SVD/ICP)
[Perception] 검출/세그멘테이션/추적
   │   ← CNN, Transformer(BEV)
[Prediction] 주변 agent 궤적 예측
   │   ← Transformer, (Diffusion)
[Planning] 내 궤적 생성/결정
   │   ← 최적화, (Diffusion 정책), 강화학습(Stage 9)
[Control] 조향/가감속
       ← 제어이론(네 강점!), 칼만필터(LU/행렬)
```
> 참고 강의: CS231n(perception), CS182(이론), CS285(RL/planning), MIT 6.S191(개념),
> Karpathy(밑바닥 구현). 자율주행 특화는 이후 별도 트랙으로 확장.
