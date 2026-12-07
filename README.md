# cv-project-2

ResNet-18 전이학습으로 피트니스 운동 사진을 12개 운동 종류로 분류하는 컴퓨터 비전 프로젝트입니다.
학습 방식(Scratch / Feature Extraction / Partial / Full Fine-tuning)별 성능을 비교하고,
틀린 사진을 운동의 시각적 특성과 촬영 조건으로 분석합니다.

## 폴더 구조

```
cv_project_2/
├── fitness_0*_*.ipynb     # 피트니스 분류 노트북 (01~05)
├── fitness_utils.py       # 04·05 노트북 공통 코드
├── fitness_dataset/       # 피트니스 데이터 (git 제외)
└── pyproject.toml / uv.lock
```

## 환경 설정

Python 3.14와 [uv](https://docs.astral.sh/uv/)를 사용합니다. PyTorch는 CUDA 12.8 빌드를 씁니다.

```powershell
uv sync
```

설치가 끝나면 노트북 커널로 `.venv`를 선택하세요.

05 노트북의 VLM 분석은 OpenAI API를 씁니다. 프로젝트 루트에 `.env` 파일을 만들고 키를 넣으세요. `.env`는 git에 올리지 않습니다.

```
OPENAI_API_KEY=...
```

## 데이터

| 폴더 | 내용 | git 포함 |
|---|---|---|
| `fitness_dataset/` | 피트니스 이미지, `metadata.csv`, `class_mapping.csv`, 학습 데이터 비율 파일(25/50/100%) | 제외 |

`fitness_dataset/`는 용량이 커서 git에 올리지 않습니다. 프로젝트 루트에 직접 넣어 주세요.
<!-- TODO: 피트니스 데이터 다운로드 방법 -->

- Train 8,118장 (원래 8,144장에서 운동하지 않는 사진 26장 제외), Validation 1,440장 (180클립), Test 1,432장
- 클립 하나는 8장(4프레임 × 카메라 2대)입니다.
- 사람과 클립이 Train·Validation·Test에 겹치지 않게 나뉘어 있습니다.

## 피트니스 노트북 순서

| 노트북 | 내용 |
|---|---|
| `fitness_01_data_check.ipynb` | 데이터 점검: CSV·이미지 대응, 클래스 구성, 손상 이미지, 사람 겹침 |
| `fitness_02_data_split_check.ipynb` | 분할 점검: 클래스 비율, 학습 데이터 비율 파일, 누수 점검 |
| `fitness_03_preprocess.ipynb` | 전처리 결정: 사람 위치 분석, 크기 맞추기 방식 비교 |
| `fitness_04_train.ipynb` | 학습: 학습 방식 × 학습 데이터 비율 실험, 학습률·배치 크기 점검 |
| `fitness_05_analysis.ipynb` | 분석: 운동별 성능, 혼동 행렬, 클립 단위 성능, 오류 원인(자세·각도·밝기·확률), 배경 점검(16×16), 라벨 오류 탐색, VLM 분석 |

04와 05 노트북은 `fitness_utils.py`(전처리, Dataset, 모델, 평가)를 함께 씁니다. 이 파일을 고친 뒤에는 커널을 재시작하세요.

### 학습 방식

`fitness_utils.py`의 `SETTINGS`에 4가지 학습 방식과 기준 학습률이 있습니다.

| 이름 | 사전학습 가중치 | 학습하는 층 | 기준 학습률 |
|---|---|---|---|
| `scratch` | 없음 | 전체 | 1e-3 |
| `feature` | ImageNet | fc | 1e-3 |
| `partial` | ImageNet | layer4, fc | 1e-4 |
| `full` | ImageNet | 전체 | 1e-4 |

학습하지 않는 층의 BatchNorm은 `set_train_mode`가 eval 상태로 두어서 통계가 바뀌지 않게 합니다.

### 최종 설정과 결과

04에서 학습률과 배치 크기를 점검해 정한 최종 설정입니다. 모두 Adam, Train 100%, 최대 30에포크, patience 5입니다.

| 학습 방식 | 학습률 | 배치 크기 | Val macro F1 (시드 42 / 43 / 44) | 평균 |
|---|---|---|---|---|
| `scratch` | 3e-4 | 32 | 0.812 / 0.809 / 0.797 | 0.806 |
| `partial` | 1e-4 | 32 | 0.866 / 0.872 / 0.880 | 0.873 |
| `full` | 1e-4 | 16 | 0.899 / 0.894 / 0.902 | 0.898 |

설정은 3시드 평균이 높고 시드 범위가 겹치지 않을 때만 바꿨습니다.

### 전처리

| 구분 | 변환 |
|---|---|
| Train | Resize 224 → CenterCrop 224 → 좌우 반전(p=0.5) → ImageNet 정규화 |
| Validation·Test | Resize 224 → CenterCrop 224 → ImageNet 정규화 (무작위 변환 없음) |

### 평가 지표

클래스별 데이터 수가 달라서 **매크로 F1**을 주 지표로 쓰고, 정확도와 recall을 함께 봅니다. Test는 마지막 평가에만 쓰고 모델 비교는 Validation으로 합니다.

### 재현성과 주의 사항

- `set_seed(seed)`로 가중치 초기값, 배치 순서, 증강의 무작위를 고정합니다.
- 학습한 가중치(`*.pt`, `*.pth`)와 임베딩(`*.npy`)은 용량이 커서 git에 올리지 않습니다.
- 저장한 `.pt`를 불러올 때는 `make_model(mode, device, weights=None)`으로 모델을 만든 뒤 가중치를 넣으세요.
