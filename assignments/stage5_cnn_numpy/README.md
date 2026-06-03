# Stage 5 — CNN을 NumPy로 (🚧 stub)

> 아직 스켈레톤 미생성. Stage 4를 끝낸 뒤 "다음 과제 생성해줘"라고 하면 채운다.

## 학습 목표
**convolution과 pooling의 forward/backward를 직접** 구현한다. 가중치 공유(weight sharing)와
local connectivity가 gradient에서 어떻게 합산되는지 손으로 확인한다.

## 대응 강의
CS231n Assignment 2 — Convolutional Networks.

## 예정 내용
- `cnn_layers.py`:
  - `conv_forward_naive / conv_backward_naive` (stride, padding 포함)
  - `max_pool_forward_naive / max_pool_backward_naive`
  - (선택) `spatial_batchnorm_forward/backward`
- `cnn.py`: `conv - relu - pool - affine - relu - affine - softmax` 3-layer ConvNet.
- 셀프테스트: 작은 입력에서 수치 gradient 검증, 알려진 커널(edge detector)로
  forward sanity, pooling의 argmax 라우팅 검증.

## C++ 직관
conv은 sliding window 위의 누적(MAC) 연산. backward에서 한 가중치가 여러 위치에
재사용되므로 gradient는 **모든 사용처에서 더해진다**(임베디드의 누산기 패턴과 같다).
naive 루프로 먼저 이해한 뒤, im2col 벡터화는 도전 과제로 남긴다.
