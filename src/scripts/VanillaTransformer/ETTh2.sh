
# chmod +x scripts/DLinear/ETTh1.sh
# bash scripts/DLinear/ETTh1.sh
# src/scripts/DLinear/ETTh1.sh

set -euo pipefail

model_name=VanillaTransformer
data_name=ETTh2
seq_len=336
batch_size=64

default_cfg=./src/configs/default_setting.yaml
model_cfg=./src/configs/model_setting.yaml
data_dir=./dataset

for p in 96 192 336 720; do
  exp=${model_name}_${data_name}_L${seq_len}_P${p}
  accelerate launch src/main.py \
    --model_name $model_name \
    --default_cfg $default_cfg \
    --model_cfg   $model_cfg \
    DATASET.datadir $data_dir \
    DATASET.dataname $data_name \
    DATASET.seq_len $seq_len \
    DATASET.pred_len $p \
    TRAIN.batch_size $batch_size \
    MODELSETTING.d_model 256 \
    MODELSETTING.num_layers 2 \
    MODELSETTING.nhead 4 \
    MODELSETTING.dim_feedforward 1024 \
    OPTIMIZER.lr 0.0005 \
    DEFAULT.exp_name $exp
done
