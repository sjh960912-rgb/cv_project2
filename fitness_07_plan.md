# 07 Test 노트북 계획 (fitness_07_test.ipynb)

## 정해진 것 (다시 정하지 않음)
- 최종 설정 : **K2** = 위치 · 크기 증강(75 ~ 100%) + 입력 320 + 학습률 0.00005 + label smoothing 0.1 (Adam, 배치 16, 조기 종료 5, 좌우 반전)
- Test는 **K2 시드 42 모델 하나로 한 번만** 평가. 시드 43 · 44는 Test에 쓰지 않음.
- 세 시드 평균 ± 표준편차는 **Val 결과로만** 적음 : K2 0.934 · 0.933 · 0.926 (0.931 ± 0.005)
- Test 결과를 보고 설정 · 시드를 바꾸지 않음.
- 다른 팀 점수는 쓰지 않음.

## 쓸 파일
- 체크포인트 : `fitness_dataset/eda_outputs/checkpoints/improve_K2_lr5e-5_smooth.pt` (model.state_dict, fc는 Linear(512 → 12), Dropout 없음)
- Val 예측(점검용) : `fitness_dataset/eda_outputs/improve/K2_lr5e-5_smooth_val_pred.npy`
- 기록 : `fitness_dataset/eda_outputs/improve/improve_results.csv` (K2 · C_auto 세 시드, 학습 분)
- 기준 비교 : `fitness_dataset/eda_outputs/val_preds_final.csv` (04 Full 시드 42, mode == 'full')
- Train 제외 목록 : `fitness_dataset/eda_outputs/exclude_train_non_exercise.csv` (26장, Train만 해당. Test에는 적용하지 않음)
- 공용 함수 : `fitness_utils.py`의 `make_model("full", device, weights=None)`, `FitnessDataset`, `evaluate`, `MEAN`, `STD`

## 평가 전처리
- Val · Test 같게 : `Resize(320) → CenterCrop(320) → ToTensor → Normalize(MEAN, STD)` (06 `make_tf(False, 320)`과 같음, 증강 없음)

## 셀 구성
1. **제목 · 목적 (md)** : 05 · 06과 같은 머리말. "Test는 이 노트북에서 한 번만 평가" 명시. 진행 흐름 목록.
2. **준비 (code)** : import, ROOT · OUT_DIR · CKPT 경로, meta 읽기, Val · Test 나누기, CLASS_NAMES, ROW · DEAD · LEG · Y_EX 인덱스, JPEG 그림 설정.
3. **모델 불러오기 · Val 점검 (md + code)** : 체크포인트를 불러 Val을 다시 예측 → 매크로 F1이 0.934이고 저장된 Val 예측과 같은지 확인 (같지 않으면 멈춤).
4. **Test 평가 (md + code)** : Test 1,432장을 한 번 예측. 예측을 `eda_outputs/test_preds_final.csv`(image_id, true, pred, 운동별 확률)로 저장. 다시 실행해도 파일이 있으면 불러오기.
5. **Val과 Test 비교 표 (code)** : 매크로 F1, 정확도, 바벨 로우 recall, 로우 ↔ 데드리프트, 레그 레이즈 → Y, 틀린 장수 (06의 summarize와 같은 지표).
6. **운동별 F1 · recall (code)** : Val · Test 나란히, 차이가 큰 운동 표시.
7. **혼동 행렬 (code)** : Val · Test 나란히 (05 셀 25와 같은 그림 방식 : 비율 색, 장수 숫자).
8. **해석 (md)** : 형식 = 이 표로 확인한 것 → 해석 → 판단. Test 세 사람(Z24 · Z59 · Z83)은 Train · Val에 없는 사람 → Val → Test 차이는 "다른 사람에게 일반화" 문제로 해석. 바벨 로우 · 데드리프트 · 덤벨 로우 · 런지는 Test에서 Z24 한 사람.
9. **학습 비용 · 시드 표 (code + md)** : 기준(04 Full) · C_auto · K2의 세 시드 Val F1, 평균 ± 표준편차, 학습 시간 평균(7.6분 → 14.6분), 학습 파라미터 수.
10. **최종 정리 (md)** : 최종 모델, Val · Test 성능, 남은 약점.
11. **한계 · 다음에 해 보고 싶은 것 (md)**
    - 라벨 오류 의심 2장 : 최종 Train에 포함된 채로 학습. 확인 후 고쳐 다시 학습해 보고 싶음.
    - 가운데 자르기로 발끝 잘림 : 바운딩 박스로 사람 영역 자르기. **사람 크롭(Faster R-CNN, 여백 10 · 30%)은 해 봤고 0.919 · 0.912로 최종보다 낮아 06에서 뺐음** → "해 보지 않았다"로 쓰지 말 것.
    - 운동 전후 장면 : 02에서 Train 상위 240위 마지막 프레임만 확인해 26장 제외. Val · Test에 남아 있음(06 남은 오답 확인 : 14장 중 10장). 전체 검토 후 다시 학습해 보고 싶음.
    - 바벨 로우 ↔ 데드리프트 : 사진 한 장에 움직임 방향이 없음. 여러 프레임 · 자세 키포인트는 과제 범위 밖.
    - SGD는 해 보지 않음 (Adam · AdamW만). 학습률과 스케줄을 함께 찾아야 해서 우선순위를 낮춤.

## 실행 · 확인 방법
- 커널 : 프로젝트 `.venv` (torch 있음). GPU RTX 5060.
- 학습하는 셀은 없음. 체크포인트만 불러옴.
- 다 만든 뒤 확인 : 실행 번호 순서, 에러 출력 없음, Val 점검이 0.934, 다른 팀 점수 문장 없음.
- VS Code에서 노트북을 열어 둔 채 저장하면 덮어써지므로, 수정 전후로 Revert File.

## 07 이후 할 일
- 05 마무리 정리(메모리 `fitness-05-final-cleanup`) : 색 증강 표현, 백본 · 분류기 학습률 구분, "다른 장소 일반화" 한계, 분석 모델 메모.
- 05 · 06 · 07을 팀 저장소 `sjh960912` 브랜치에 올리기 (01 ~ 04는 올림, 커밋 c7b706f). 브랜치의 bgaware 파일 정리는 팀 확인 후.
