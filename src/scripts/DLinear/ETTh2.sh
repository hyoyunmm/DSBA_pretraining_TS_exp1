# chmod +x scripts/DLinear/ETTh1.sh
# bash scripts/DLinear/ETTh1.sh
# src/scripts/DLinear/ETTh1.sh
window_size=96
data_name=ETTh2
model_name=DLinear
batch_size=64

# 데이터 폴더 (파일은 dataset/ETTh1.csv)
data_dir=./dataset

# 공통 설정 파일 경로 (src 안에 있음)
default_cfg=./src/configs/default_setting.yaml
model_cfg=./src/configs/model_setting.yaml

# ---------- Run: pred_len = 96 ----------
accelerate launch src/main.py \
  --model_name $model_name \
  --default_cfg $default_cfg \
  --model_cfg $model_cfg \
  DATASET.datadir $data_dir \
  DATASET.dataname $data_name \
  DATASET.window_size $window_size \
  DATASET.pred_len 96 \
  DEFAULT.exp_name forecasting_${data_name}_${window_size}_96 \
  TRAIN.batch_size $batch_size \
  MODELSETTING.d_model 16

# ---------- Run: pred_len = 192 ----------
accelerate launch src/main.py \
  --model_name $model_name \
  --default_cfg $default_cfg \
  --model_cfg $model_cfg \
  DATASET.datadir $data_dir \
  DATASET.dataname $data_name \
  DATASET.window_size $window_size \
  DATASET.pred_len 192 \
  DEFAULT.exp_name forecasting_${data_name}_${window_size}_192 \
  TRAIN.batch_size $batch_size \
  MODELSETTING.d_model 16

# ---------- Run: pred_len = 336 ----------
accelerate launch src/main.py \
  --model_name $model_name \
  --default_cfg $default_cfg \
  --model_cfg $model_cfg \
  DATASET.datadir $data_dir \
  DATASET.dataname $data_name \
  DATASET.window_size $window_size \
  DATASET.pred_len 336 \
  DEFAULT.exp_name forecasting_${data_name}_${window_size}_336 \
  TRAIN.batch_size $batch_size \
  MODELSETTING.d_model 16

# ---------- Run: pred_len = 720 ----------
accelerate launch src/main.py \
  --model_name $model_name \
  --default_cfg $default_cfg \
  --model_cfg $model_cfg \
  DATASET.datadir $data_dir \
  DATASET.dataname $data_name \
  DATASET.window_size $window_size \
  DATASET.pred_len 720 \
  DEFAULT.exp_name forecasting_${data_name}_${window_size}_720 \
  TRAIN.batch_size $batch_size \
  MODELSETTING.d_model 16
