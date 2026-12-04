# cv-project-2

ResNet-18 전이학습으로 이미지를 분류하는 컴퓨터 비전 실습 프로젝트입니다.

- **피트니스 운동 종류 분류** (메인): 운동 사진을 12개 운동 종류로 분류
- **Oxford-IIIT Pet 품종 분류** (예제): 개·고양이 37개 품종 분류

## 폴더 구조

```
cv_project_2/
├── fitness_0*_*.ipynb     # 피트니스 분류 노트북 (01~05)
├── fitness_utils.py       # 04·05 노트북 공통 코드
├── fitness_dataset/       # 피트니스 데이터 (git 제외)
├── oxford_dataset/        # Oxford-IIIT Pet 데이터
├── Oxford_Pet 전이학습 코드 작성 및 흐름.ipynb
└── pyproject.toml / uv.lock
```

## 환경 설정

Python 3.14와 [uv](https://docs.astral.sh/uv/)를 사용합니다. PyTorch는 CUDA 12.8 빌드를 씁니다.

```powershell
uv sync
```

설치가 끝나면 노트북 커널로 `.venv`를 선택하세요.

## 데이터

| 폴더 | 내용 | git 포함 |
|---|---|---|
| `fitness_dataset/` | 피트니스 이미지, `metadata.csv`, `class_mapping.csv`, 학습 데이터 비율 파일(25/50/100%) | 제외 |
| `oxford_dataset/` | Oxford-IIIT Pet 이미지, 마스크, 머리 박스, train/val/test CSV | 포함 |

`fitness_dataset/`는 용량이 커서 git에 올리지 않습니다. 프로젝트 루트에 직접 넣어 주세요.
<!-- TODO: 피트니스 데이터 다운로드 방법 -->

## 피트니스 노트북 순서

| 노트북 | 내용 |
|---|---|
| `fitness_01_data_check.ipynb` | 데이터 점검: CSV·이미지 대응, 클래스 구성, 손상 이미지 |
| `fitness_02_data_split_check.ipynb` | 분할 점검: 클래스 비율, 학습 데이터 비율 파일, 누수 점검 |
| `fitness_03_preprocess.ipynb` | 전처리 결정: 사람 위치 분석, 크기 맞추기 방식 비교 |
| `fitness_04_train.ipynb` | 학습: 학습 방식 × 학습 데이터 비율 실험 |
| `fitness_05_analysis.ipynb` | 분석: 운동별 F1, 혼동 행렬, 클립 단위 성능 |

04와 05 노트북은 `fitness_utils.py`(전처리, Dataset, 모델, 평가)를 함께 씁니다. 이 파일을 고친 뒤에는 커널을 재시작하세요.

학습 방식(`SETTINGS`)은 다음 4가지입니다.

| 이름 | 사전학습 가중치 | 학습하는 층 | 학습률 |
|---|---|---|---|
| `scratch` | 없음 | 전체 | 1e-3 |
| `feature` | ImageNet | fc | 1e-3 |
| `partial` | ImageNet | layer4, fc | 1e-4 |
| `full` | ImageNet | 전체 | 1e-4 |

학습하지 않는 층의 BatchNorm은 `set_train_mode`가 eval 상태로 두어서 통계가 바뀌지 않게 합니다.

### 전처리

| 구분 | 변환 |
|---|---|
| Train | Resize 224 → CenterCrop 224 → 좌우 반전(p=0.5) → ImageNet 정규화 |
| Validation·Test | Resize 224 → CenterCrop 224 → ImageNet 정규화 (무작위 변환 없음) |

### 평가 지표

클래스별 데이터 수가 달라서 **매크로 F1**을 주 지표로 쓰고, 정확도와 평균 손실을 함께 기록합니다. Test는 마지막 평가에만 쓰고 모델 비교는 Validation으로 합니다.

### 재현성과 주의 사항

- `set_seed(seed)`로 가중치 초기값, 배치 순서, 증강의 무작위를 고정합니다.
- 학습한 가중치(`*.pt`, `*.pth`)와 임베딩(`*.npy`)은 용량이 커서 git에 올리지 않습니다.
- 저장한 `.pt`를 불러올 때는 `make_model(mode, device, weights=None)`으로 모델을 만든 뒤 가중치를 넣으세요.

## Oxford-IIIT Pet 예제

`Oxford_Pet 전이학습 코드 작성 및 흐름.ipynb`에서 환경 확인부터 학습·평가까지 단계별로 진행합니다. 데이터 설명은 `oxford_dataset/README.txt`에 있습니다.
