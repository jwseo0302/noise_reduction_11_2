# 2026 신호 및 시스템 2차 챌린지

## 1. 프로젝트 소개

본 프로젝트는 딥러닝 기반 음성 잡음 제거 모델인 MP-SENet을
활용하여 잡음이 포함된 음성에서 배경 잡음을 제거하고
말소리의 특징을 보존하는 것을 목적으로 한다.

## 2. 개발 환경

- OS: Windows 11
- IDE: Visual Studio Code
- Python: 3.12.16
- PyTorch: 2.8.0+cu128
- GPU: NVIDIA GeForce RTX 5070 Ti (16GB)
- 가상환경: Miniconda

## 3. 모델 및 알고리즘

MP-SENet(Magnitude and Phase Speech Enhancement Network)을
사용하였다.

STFT를 이용하여 입력 음성을 시간-주파수 영역으로 변환하고,
딥러닝 모델을 통해 크기 스펙트럼과 위상 스펙트럼을 복원한다.
이후 ISTFT를 이용하여 복원된 음성을 생성한다.

공식 사전학습 가중치(g_best_vb)를 초기 가중치로 사용하고,
배포된 Train 데이터로 Fine-tuning을 수행하였다.

재학습 과정에서 공식 저장소의 안내에 따라
MultiheadAttention에 batch_first=True를 적용하였다.

## 4. 데이터셋

- Train: 1,296쌍
- Validation: 164쌍
- Sampling Rate: 16,000 Hz
- Channel: Mono
- 음성 길이: 3초 (48,000 samples)

Train 데이터는 모델 학습에 사용하였으며,
Validation 데이터는 모델 성능 평가 및 가중치 선택에 사용하였다.

VoiceBank+DEMAND 데이터로 학습된 공개 사전학습 가중치를
사용하였으며, 해당 외부 데이터셋을 직접 다운로드하여
추가 학습에 사용하지는 않았다.

## 5. 모델 학습 설정

| 항목 | 설정 |
|---|---|
| Model | MP-SENet |
| Optimizer | AdamW |
| Batch Size | 1 |
| Maximum Epoch | 10 |
| Seed | 42 |
| FFT Size | 400 |
| Hop Size | 100 |
| Window Size | 400 |
| Compress Factor | 0.3 |
| Early Stopping Patience | 5 |

손실 함수는 크기 스펙트럼 손실, 위상 손실,
복소수 스펙트럼 손실, 파형 복원 손실을 조합하여 사용하였다.

데이터 증강 실험에서는 기존 잡음 성분의 크기를
-3 dB부터 +3 dB 범위에서 무작위로 조절하였다.

## 6. 학습 실험 결과

| 실험 | 학습률 | 데이터 증강 | Best Epoch | PESQ-WB | SNR(dB) |
|---|---:|---|---:|---:|---:|
| Experiment 1 | 0.0001 | X | 8 | 3.027103 | 18.242231 |
| Experiment 2 | 0.00005 | X | 9 | 2.966319 | 18.039412 |
| Experiment 3 | 0.00005 | O | 10 | 2.976655 | 18.131935 |
| Experiment 4 | 0.0001 | O | 9 | 3.029680 | 18.144884 |

Validation 평균 PESQ-WB가 가장 높은 Experiment 4의
9 Epoch 가중치를 최종 모델로 선택하였다.

## 7. 최종 Validation 평가 결과

제출용 추론 프로그램으로 생성한 WAV 파일 164개를 평가하였다.

| 평가 지표 | 잡음 제거 전 | 잡음 제거 후 |
|---|---:|---:|
| PESQ-WB | 1.394672 | 3.029634 |
| SNR(dB) | 9.634146 | 18.144821 |

- PESQ-WB 개선량: +1.634962
- SNR 개선량: +8.510675 dB

## 8. 폴더 구조

```text
submission/
├── main.py
├── dataset.py
├── env.py
├── utils.py
├── models/
├── weights/
│   ├── best_model.pt
│   └── config.json
├── requirements.txt
├── README.md
├── LICENSE
├── input/
└── output/
```

## 9. 실행 환경 설치

Miniconda를 사용하여 Python 가상환경을 생성한다.

```bash
conda create -n mpsenet --override-channels -c conda-forge python=3.12 pesq=0.0.4 pip -y
conda activate mpsenet
```

CUDA 12.8 기반 PyTorch를 설치한다.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

나머지 패키지를 설치한다.

```bash
python -m pip install -r requirements.txt
```

GPU를 사용할 수 없는 환경에서는 CPU로 추론을 수행한다.

## 10. 실행 방법

1. input 폴더에 잡음 제거 대상 WAV 파일을 넣는다.
2. 터미널에서 다음 명령어를 실행한다.

```bash
python main.py
```

3. output 폴더에서 잡음이 제거된 WAV 파일을 확인한다.

입력 파일과 출력 파일의 파일명, 샘플링 주파수,
채널 수 및 샘플 수는 동일하게 유지된다.

## 11. 모델 가중치

- 경로: weights/best_model.pt
- 모델 설정: weights/config.json
- 선택 모델: Experiment 4
- Best Epoch: 9

학습된 가중치를 포함하고 있으므로 추론 과정에서
추가 학습이나 모델 다운로드가 필요하지 않다.

## 12. 참고 자료

- MP-SENet 공식 GitHub:
  https://github.com/yxlu-0102/MP-SENet

- MP-SENet 논문:
  https://arxiv.org/abs/2305.13686

- 사전학습 가중치: best_ckpt/g_best_vb

- 생성형 AI 활용: ChatGPT를 활용하여 모델 학습 코드,
  실행 환경 구성, 성능 평가 코드 작성 및 오류 해결을 진행하였다.
- MP-SENet 원본 코드 커밋: 실제 출력된 커밋 해시