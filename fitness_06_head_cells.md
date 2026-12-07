# 06에 추가할 셀 : 2층 분류기 (Run All이 끝난 뒤 06 맨 끝에 붙임)

튜터님 제안 : 마지막 분류기를 `512 → 12`에서 `512 → 세모 → 12`로 바꿔 보기.

## 마크다운 셀

### 추가 실험 : 2층 분류기

**목적** : 튜터님 제안으로, 마지막 분류기를 한 층(512 → 12)에서 두 층(512 → 256 → 12)으로 바꿔 봅니다.  
분류기가 특징을 한 번 더 조합할 수 있고, 중간의 Dropout이 과적합을 줄일 수 있습니다.  
- H1. Feature Extraction + 2층 분류기 : 백본을 고정해 학습되는 부분이 분류기뿐인 방식이라 효과가 가장 클 것으로 예상합니다.  
04에서 Feature Extraction은 Train 손실이 약 0.23에서 멈춰 "고정된 특징이 한계"로 보고 튜닝에서 뺐습니다.  
기준은 04 Feature Extraction 시드 42(학습률 0.001, 배치 32)입니다.  
- H2. Full + 2층 분류기 : 최종 후보의 성능을 올리려는 실험입니다. 백본도 함께 학습되어 효과는 작을 것으로 예상합니다.

| 옵션 | 기준 | 바꾼 값 |
|---|---|---|
| 분류기 | Linear(512 → 12) | Linear(512 → 256) → ReLU → Dropout(0.3) → Linear(256 → 12) |
| H1 학습 방식 | Feature Extraction (분류기만, 학습률 0.001, 배치 32) | 그대로 |
| H2 학습 방식 | Full (학습률 0.0001, 배치 16) | 그대로 |

## 코드 셀 (초안, 붙일 때 시험 후 확정)

```python
def mlp_head(hidden=256, p=0.3):
    return nn.Sequential(nn.Linear(512, hidden), nn.ReLU(), nn.Dropout(p), nn.Linear(hidden, 12))

def run_head_experiment(name, mode, lr, batch, hidden=256):
    """분류기만 2층으로 바꾼 학습 (나머지는 그 방식의 04 설정). 이미 끝났으면 저장된 결과를 불러옴"""
    pred_file, hist_file = IMP_DIR / f"{name}_val_pred.npy", IMP_DIR / f"{name}_history.csv"
    if RESULT_CSV.exists() and pred_file.exists():
        done = pd.read_csv(RESULT_CSV, encoding="utf-8-sig")
        if name in set(done["실험"]):
            print(f"{name} : 저장된 결과를 불러옵니다.")
            return done[done["실험"] == name].iloc[0].to_dict()
    set_seed(SEED)
    loader = DataLoader(FitnessDataset(train_df, ROOT, make_tf(True)), batch_size=batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(FitnessDataset(val_df, ROOT, make_tf(False)), batch_size=64, shuffle=False, num_workers=0)
    model = make_model(mode, device)
    model.fc = mlp_head(hidden).to(device)                     # 새 분류기는 학습 대상
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    hist, best, wait = [], {"f1": -1}, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        set_train_mode(model)                                  # Feature Extraction은 백본 BatchNorm 통계 고정
        t0, total, n = perf_counter(), 0.0, 0
        for x, t in loader:
            x, t = x.to(device), t.to(device)
            opt.zero_grad(); loss = loss_fn(model(x), t); loss.backward(); opt.step()
            total += loss.item() * len(t); n += len(t)
        sec = perf_counter() - t0
        val_loss, f1, acc, pred, _ = evaluate(model, val_loader, device)
        hist.append({"에포크": epoch, "단계": mode, "Train 손실": total / n, "Val 손실": val_loss,
                     "Val 매크로 F1": f1, "Val 정확도": acc, "학습 초": sec})
        print(f"{name} 에포크 {epoch:2d} : Train 손실 {total / n:.3f}, Val 손실 {val_loss:.3f}, Val F1 {f1:.3f}, {sec:.0f}초")
        if f1 > best["f1"]:
            best = {"f1": f1, "epoch": epoch, "pred": pred, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    hist = pd.DataFrame(hist)
    row = {"실험": name, "시드": SEED, "옵션": json.dumps({"mode": mode, "head": f"mlp{hidden}", "lr": lr, "batch": batch}),
           "최고 에포크": best["epoch"], "실행 에포크": len(hist), "총 학습 분": hist["학습 초"].sum() / 60,
           "학습 파라미터": sum(p.numel() for p in model.parameters() if p.requires_grad),
           **summarize(best["pred"]), **loss_rise(hist["Val 손실"])}
    torch.save(best["state"], CKPT_DIR / f"improve_{name}.pt"); np.save(pred_file, best["pred"])
    hist.to_csv(hist_file, index=False, encoding="utf-8-sig")
    done = pd.read_csv(RESULT_CSV, encoding="utf-8-sig")
    pd.concat([done[done["실험"] != name], pd.DataFrame([row])], ignore_index=True).to_csv(RESULT_CSV, index=False, encoding="utf-8-sig")
    return row

row_H1 = run_head_experiment("H1_feature_mlp", "feature", lr=1e-3, batch=32)
row_H2 = run_head_experiment("H2_full_mlp", "full", lr=LR, batch=BATCH)

# 기준 : 04 Feature Extraction 시드 42 (baseline_results.csv), 04 Full 시드 42
fe = pd.read_csv(OUT_DIR / "baseline_results.csv", encoding="utf-8-sig").query("mode == 'feature' and ratio == 100 and seed == 42").iloc[0]
display(pd.DataFrame([
    {"설정": "04 Feature Extraction (1층)", "매크로 F1": fe["val_f1"], "정확도": fe["val_acc"]},
    {"설정": "H1 Feature Extraction + 2층", "매크로 F1": row_H1["매크로 F1"], "정확도": row_H1["정확도"]},
    {"설정": "04 Full (1층) = 기준", "매크로 F1": base_row["매크로 F1"], "정확도": base_row["정확도"]},
    {"설정": "H2 Full + 2층", "매크로 F1": row_H2["매크로 F1"], "정확도": row_H2["정확도"]},
]).round(3))
show_result(row_H2)
```

## 해석 셀 (실행 후 작성)
**이 표로 확인한 것**
- H1 : 04 Feature Extraction → 
- H2 : 기준 0.899 → 

**해석**
- 
→ **판단 : **

## 붙일 때 확인할 것
- 04 Feature Extraction 기준 행이 `baseline_results.csv`에 `mode == 'feature'`, `ratio == 100`, `seed == 42`로 있는지
- H2가 기준보다 0.005 넘게 오르면, 07 후보와 합치기(C_auto)에 넣을지 따로 판단 (C_auto는 이미 끝난 뒤라 자동으로 들어가지 않음)
