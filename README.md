# DSBA_pretraining_TS_exp1

# Time Series Forecasting — ETTh Benchmarks (Vanilla LSTM / Transformer)
This repo contains a minimal yet complete forecasting pipeline built on **Accelerate + PyTorch**, evaluated on **ETTh1/ETTh2** with sequence length **L=336** and horizons **P ∈ {96, 192, 336, 720}**.

# 1. Pipeline 개요
## 데이터 & 전처리
- Goal: ETT(ETTh1/ETTh2/ETTm1/ETTm2) 다변량 시계열에서 여러 예측 길이(P=96/192/336/720)로 baseline 비교
- Models: Vanilla LSTM, Vanilla Transformer
- This repo: Accelerate + PyTorch 기반의 가벼운/명확한 실험 파이프라인을 완성하고, LSTM/Transformer 중심으로 실험
- Scaling: StandardScaler 를 train에만 fit → train/val/test 모두 transform (리포팅 시 inverse-transform 후 지표 계산)

## TL;DR
- epoch: 20, batch size: 64
- window size L: 336
- pred len P: {96, 192, 336, 720}
- Train/Val/Test split: **0.7 / 0.1 / 0.2** (chronological)
- **StandardScaler** fit on train; inverse-scaling for reporting metrics
- **Objective**: MSE; max epochs=20
- **Metrics**: MSE / RMSE / MAE / MAPE / RSE (lower is better)

# 2. 코드 수정
## 함수 수정 내용
- create_dataloader(cfg): CSV 로드 → 시계열 정렬/정리 → 스케일링 적용 → (X, y) 윈도 생성 → train/val/test Dataloader 반환
- training_dl(model, batch, …): 모델 입력 텐서 구성, Loss=MSE(스케일된 값 기준) 계산, Backprop
- test_dl(model, batch, …): 추론 결과 역스케일링 → MSE/MAE/RMSE/MAPE/RSE 계산, JSON/CSV로 저장

---

# 3. Results — Test (Best ckpt selected by Val MSE)

### Vanilla LSTM (L=336, ETTh*)
| dataset | pred_len |    MSE |    MAE |
| :------ | -------: | -----: | -----: |
| ETTh1   |       96 | **0.6481** | **0.5816** |
| ETTh1   |      192 | 0.6969 | 0.6040 |
| ETTh1   |      336 | 0.8118 | 0.6654 |
| ETTh1   |      720 | 0.9876 | 0.7317 |
| ETTh2   |       96 | **0.3586 | **0.4693** |
| ETTh2   |      192 | 0.4512 | 0.4978 |
| ETTh2   |      336 | 0.4512 | 0.5154 |
| ETTh2   |      720 | 0.7103 | 0.6336 |

### Vanilla LSTM (L=336, ETTm*)
| dataset | pred_len |    MSE |    MAE |
| :------ | -------: | -----: | -----: |
| ETTm1   |       96 | **0.5431** | **0.5130** |
| ETTm1   |      192 | 0.6091 | 0.5528 |
| ETTm1   |      336 | 0.6820 | 0.5939 |
| ETTm1   |      720 | 0.8719 | 0.6670 |
| ETTm2   |       96 | **0.2207** | **0.3418** |
| ETTm2   |      192 | 0.2714 | 0.3780 |
| ETTm2   |      336 | 0.3839 | 0.4581 |
| ETTm2   |      720 | 0.4809 | 0.4977 |

### Vanilla Transformer — ETTh (L=336, Test)
| dataset | pred_len |    MSE |    MAE |
| :------ | -------: | -----: | -----: |
| ETTh1   |       96 | **0.5720** | **0.5470** |
| ETTh1   |      192 | 0.7035 | 0.6135 |
| ETTh1   |      336 | 0.7035 | 0.6168 |
| ETTh1   |      720 | 1.0640 | 0.7899 |
| ETTh2   |       96 | **0.2807** | **0.3997** |
| ETTh2   |      192 | 0.2745 | 0.4004 |
| ETTh2   |      336 | 0.3165 | 0.4284 |
| ETTh2   |      720 | 0.5257 | 0.5561 |

### Vanilla Transformer — ETTm (L=336, Test)
| dataset | pred_len |    MSE |    MAE |
| :------ | -------: | -----: | -----: |
| ETTm1   |       96 | **0.5114** | **0.4950** |
| ETTm1   |      192 | 0.5438 | 0.5295 |
| ETTm1   |      336 | 0.6863 | 0.6003 |
| ETTm1   |      720 | 0.8083 | 0.6516 |
| ETTm2   |       96 | **0.1259** | **0.2516** |
| ETTm2   |      192 | 0.1647 | 0.2933 |
| ETTm2   |      336 | 0.2085 | 0.3352 |
| ETTm2   |      720 | 0.3477 | 0.4444 |

> 한 줄 요약(테스트 MSE 기준)
ETTh: Transformer 우세
ETTm: Transformer 우세
P가 길어질수록(특히 720) 두 모델 모두 성능 하락이 뚜렷

---

# 4. Discussion
1. Horizon(P) ↑ → 성능↓
- 96 → 720으로 갈수록 대부분의 조합에서 MSE/MAE 증가.
- 장기 예측에서 베이스라인의 한계가 명확(특히 ETTh1).
2. Transformer의 전반적 우위
- 멀티헤드 어텐션으로 장기 의존성/주기성 포착에 유리 → 다수 조합에서 LSTM 대비 낮은 MSE/MAE.
- 다만 학습 안정성과 하이퍼파라미터 민감도에 유의(초기화/정규화/워머프 등).
3. 데이터셋 특성差
  ETTh2, ETTm2에서 Transformer 우위 폭이 큼.
  데이터 노이즈/주기성 구조에 따라 모델 간 격차가 달라짐.

# 5. Limitation
- 본 표는 L=336 기준(일관성). 문헌 재현은 ETTm(L=96) 추가 러닝 권장.
- forecasting_best_results.json(val-best)도 함께 집계해 val-best 표를 보완 가능.
- 하이퍼파라미터 튜닝:
  LSTM: d_model, num_layers, dropout
  Transformer: d_model, n_heads, ffn_dim, dropout, lr schedule, weight_decay
  P별 최적값이 상이할 수 있으므로 grid/BO 권장.
- 피처 확장: 시간 임베딩(시/요일/월 sin/cos), 공휴일, 외생 변수 추가.
- 추가 베이스라인: DLinear, N-BEATS, TCN 등 비교 확대.
