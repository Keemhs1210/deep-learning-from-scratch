# Stage 7 — RNN/LSTM → Attention/Transformer 기초 (🚧 stub)

> 아직 스켈레톤 미생성. Stage 6을 끝낸 뒤 "다음 과제 생성해줘"라고 하면 채운다.

## 학습 목표
시퀀스 모델의 **시간축 역전파(BPTT)**를 이해하고, RNN → LSTM → self-attention →
미니 Transformer로 올라가며 "왜 attention이 등장했는지"를 구현으로 체감한다.

## 대응 강의
CS231n Assignment 3 (RNN captioning) / Karpathy makemore · nanoGPT.

## 예정 내용
- `rnn_layers.py` (NumPy): `rnn_step_forward/backward`, `rnn_forward/backward`(시퀀스 펼침),
  `lstm_step_forward/backward`. BPTT를 직접.
- `char_rnn.py`: 문자 단위 언어모델 (makemore 스타일) — 작은 텍스트로 학습/샘플링.
- `attention.py`: scaled dot-product attention, causal mask, multi-head.
- `mini_gpt.py` (PyTorch): nanoGPT 축소판 — block 1~2개로 다음 토큰 예측.
- 셀프테스트: RNN/LSTM step의 수치 gradient, attention의 mask 동작,
  과적합으로 짧은 시퀀스 암기.

## C++ 직관
RNN의 hidden state는 시간에 걸친 누적 레지스터. BPTT는 그 레지스터를 거꾸로 풀며
gradient를 시간축으로 더하는 것. LSTM의 gate는 정보 흐름 제어 밸브로 본다.
