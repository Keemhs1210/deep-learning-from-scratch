# 03. CNN — 합성곱 신경망 (perception의 토대)

## 한 줄
이미지의 **국소성**과 **위치 불변성**을 가중치 공유로 활용하는 신경망. 자율주행 카메라
perception(검출·세그멘테이션·깊이추정)의 기본 백본.

## 직관
- **합성곱(conv)**: 작은 커널(필터)을 이미지 위로 슬라이딩하며 국소 패치와 내적 → 특징맵.
  같은 커널을 모든 위치에 재사용 = **가중치 공유**(파라미터 급감 + 위치 불변).
  C++ 직관: 작은 윈도우의 MAC(곱-누산)을 전 영역에 스캔. FIR 필터의 2D 버전.
- **계층 구조**: 얕은 층 = 엣지/색, 깊은 층 = 부품→물체. 수용영역(receptive field)이 깊을수록 넓어짐.
- **풀링(pooling)**: 다운샘플링(max/avg)으로 해상도↓, 불변성·수용영역↑.

## 핵심 하이퍼파라미터
- **kernel size**(3×3 표준), **stride**(보폭, 다운샘플), **padding**(가장자리 보존),
  **channels**(필터 개수 = 특징 종류 수).
- 출력 크기: `out = (in + 2·pad − kernel)/stride + 1`. 이 식 손에 익히면 shape 디버깅이 쉽다.

## backward (왜 직접 짜보나)
- conv의 backward도 결국 합성곱(상관) 연산. 커널이 여러 위치에 재사용됐으므로 gradient는
  **모든 사용처에서 합산**(임베디드 누산기 패턴). → `assignments/stage5_cnn_numpy`에서 직접.
- 실무 가속: im2col로 패치를 펼쳐 거대한 행렬곱(GEMM) 한 방으로(02 행렬곱 직관).

## 주요 구조 (참고)
LeNet→AlexNet→VGG(3×3 쌓기)→ResNet(잔차연결로 깊게)→ 경량(MobileNet, depthwise).
자율주행 백본은 ResNet/EfficientNet 계열 + FPN(다중 스케일)이 흔함.

## 자율주행 연결
- **2D 검출/세그멘테이션**: 차선, 차량, 보행자, 신호.
- **BEV 인코딩 전단**: 카메라 특징 추출 후 Transformer로 융합(→ [04 Transformer](04_transformer.md)).
- **깊이/occupancy 추정**: 단안/스테레오 깊이, occupancy grid.
- 온디바이스 실시간성 ⇒ 경량 CNN + 양자화(임베디드 강점과 직결).

## 흔한 오해 / 체크
- conv는 채널 전체에 대해 합산(3D 커널). 출력 채널 수 = 필터 개수.
- BatchNorm은 train/eval 동작이 다르다(이동평균). 추론 시 모드 전환 필수.
- 입력 정규화/채널 순서(NCHW vs NHWC) 실수 잦음.

## 짝 실습
`assignments/stage5_cnn_numpy` — conv/pool forward·backward 직접(naive→im2col).
PyTorch 버전은 `assignments/stage6_pytorch`.

## 더 볼 것
CS231n CNN 강의·노트 / MIT 6.S191 CNN / ResNet 논문(He 2015).
