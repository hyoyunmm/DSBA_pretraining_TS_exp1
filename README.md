# DSBA_pretraining_TS_exp1

python src/main.py
   ↓ (arguments.py) 설정 로드/병합
   ↓ (main.py) Accelerator 준비, 로그/저장폴더 준비
   ↓ create_dataloader(...)         # data_provider/factory.py
        └─ load_dataset(...)        # data_provider/load_dataset.py
        └─ BuildDataset(...)        # data_provider/build_dataset.py
        └─ DataLoader 3종 반환 (train/valid/test), var(특징수)
   ↓ 모델 생성 (models/factory.py → models/__init__.py)
   ↓ training_dl(...)               # exp_builder.py
        └─ 배치 입력 정리 → model(...) → loss → backward/step
        └─ 주기적으로 test_dl(..., name='VALID')로 검증/체크포인트
   ↓ 학습 종료 후 best_model 로드
   ↓ test_dl(..., name='TEST')      # 지표 계산/저장


