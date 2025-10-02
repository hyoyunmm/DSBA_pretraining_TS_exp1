import wandb
import time
import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from collections import OrderedDict
from accelerate import Accelerator
from accelerate.logging import get_logger

from utils.metrics import cal_metric
from utils.utils import Float32Encoder
from utils.tools import EarlyStopping, adjust_learning_rate, check_forecasting_graph

_logger = get_logger('train')

class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()
        
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
        
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

##
def _prepare_batch(item, device, label_len: int, pred_len: int):
    """
    dataloader item(dict) -> 모델 입력 4종과 타깃을 생성
    - x_enc: (B, L, D)
    - x_mark_enc: (B, L, K)        (없으면 (B,L,0))
    - x_dec: (B, label_len+pred_len, D)  (없으면 여기서 생성)
    - x_mark_dec: (B, label_len+pred_len, K) (없으면 (B,label_len+pred_len,0))
    - y: (B, pred_len, D)
    """
    # 1) 기본 키 이름 우선 ('x','y' 기준). 다른 이름이면 여기서 매핑하세요.
    x_enc = item.get('x_enc', item.get('x')).to(device)                # (B,L,D)
    y     = item.get('y').to(device)                                   # (B,pred_len,D)
    x_mark_enc = item.get('x_mark_enc', None)
    x_mark_dec = item.get('x_mark_dec', None)
    x_dec = item.get('x_dec', None)

    if x_mark_enc is not None:
        x_mark_enc = x_mark_enc.to(device)                             # (B,L,K)
    if x_mark_dec is not None:
        x_mark_dec = x_mark_dec.to(device)                             # (B,label_len+pred_len,K)

    # 2) x_dec 자동 구성 (없을 때)
    if x_dec is None:
        B, L, D = x_enc.shape
        ll = int(label_len)
        pl = int(pred_len)
        if ll > 0:
            hist = x_enc[:, L-ll:, :]                                  # (B,label_len,D)
        else:
            # label_len==0 → 빈 히스토리
            hist = x_enc[:, 0:0, :]                                     # (B,0,D)
        zeros = torch.zeros(B, pl, D, dtype=x_enc.dtype, device=x_enc.device)
        x_dec = torch.cat([hist, zeros], dim=1)                         # (B,label_len+pred_len,D)

    # 3) x_mark_dec 자동 보강 (없을 때)
    if x_mark_dec is None:
        if x_mark_enc is None:
            K = 0
        else:
            K = x_mark_enc.shape[-1]
        B = x_enc.shape[0]
        x_mark_dec = torch.zeros(B, label_len+pred_len, K, dtype=x_enc.dtype, device=x_enc.device)

    # 4) 시간피처 없으면 0채널 유지하도록 보장
    if x_mark_enc is None:
        B, L, D = x_enc.shape
        x_mark_enc = torch.zeros(B, L, 0, dtype=x_enc.dtype, device=x_enc.device)

    return x_enc, x_mark_enc, x_dec, x_mark_dec, y


def training_dl(
    model, trainloader, validloader, criterion, optimizer, accelerator: Accelerator, 
    epochs: int, eval_epochs: int, log_epochs: int, log_eval_iter: int, wandb_iter: int,
    use_wandb: bool, ckp_metric: str, savedir: str, model_name: str, 
    pred_len: int, label_len: int, early_stopping_metric: str, early_stopping_count: int,
    lradj: int, learning_rate: float, model_config: dict):

    # meters
    batch_time_m = AverageMeter()
    data_time_m  = AverageMeter()
    losses_m     = AverageMeter()

    # mode / warmup
    model.train()
    optimizer.zero_grad()
    end_time = time.time()
    early_stopping = EarlyStopping(patience=early_stopping_count)
    best_score = np.inf
    best_state = {}
    wandb_iteration = 0

    _logger.info(f"\n Training started")

    for epoch in range(epochs):
        epoch_time = time.time()
        losses_m.reset()
        batch_time_m.reset()
        data_time_m.reset()

        for idx, item in enumerate(trainloader):
            data_time_m.update(time.time() - end_time)

            # ====== (1) 모델 입력 구성 ======
            x_enc, x_mark_enc, x_dec, x_mark_dec, target_ts = _prepare_batch(
                item, accelerator.device, label_len, pred_len
            )
            input_ts = x_enc  # for logging rate only

            # ====== (2) 순전파 + 손실 ======
            outputs = model(x_enc, x_mark_enc, x_dec, x_mark_dec)   # (B,pred_len,D)
            loss = criterion(outputs, target_ts)

            # ====== (3) 역전파/업데이트 ======
            accelerator.backward(loss)
            optimizer.step()
            optimizer.zero_grad()

            # ====== (4) 로깅 메타 ======
            losses_m.update(loss.item(), n=target_ts.size(0))
            batch_time_m.update(time.time() - end_time)
            end_time = time.time()
            wandb_iteration += 1

            if use_wandb and wandb_iter > 0 and (wandb_iteration % wandb_iter == 0):
                train_results = OrderedDict([
                    ('lr', optimizer.param_groups[0]['lr']),
                    ('train_loss', losses_m.avg),
                ])
                wandb.log(train_results, step=idx+1)

        # ====== (5) Epoch 로그 ======
        if (epoch+1) % log_epochs == 0:
            _logger.info('EPOCH {:>3d}/{} | TRAIN [{:>4d}/{}] Loss: {loss.val:>6.4f} ({loss.avg:>6.4f}) '
                         'LR: {lr:.3e} '
                         'Time: {batch_time.val:.3f}s, {rate:>7.2f}/s ({batch_time.avg:.3f}s, {rate_avg:>7.2f}/s) '
                         'Data: {data_time.val:.3f} ({data_time.avg:.3f})'.format(
                         (epoch+1), epochs,
                         (idx+1), len(trainloader),
                         loss=losses_m,
                         lr=optimizer.param_groups[0]['lr'],
                         batch_time=batch_time_m,
                         rate=input_ts.size(0)/max(batch_time_m.val, 1e-9),
                         rate_avg=input_ts.size(0)/max(batch_time_m.avg, 1e-9),
                         data_time=data_time_m))

        # ====== (6) 검증/체크포인트/조기종료 ======
        if (epoch+1) % eval_epochs == 0:
            eval_metrics = test_dl(
                accelerator   = accelerator,
                model         = model, 
                dataloader    = validloader, 
                criterion     = criterion,
                name          = 'VALID',
                log_interval  = log_eval_iter,
                label_len     = label_len,
                pred_len      = pred_len,
                return_output = False,
                savedir       = savedir,
                model_name    = model_name,
                model_config  = model_config
            )
            model.train()

            eval_results = {f'eval_{k}': v for k, v in eval_metrics.items()}
            if use_wandb:
                wandb.log(eval_results, step=(epoch+1))

            if eval_metrics.get(ckp_metric, np.inf) < best_score:
                prev = best_score
                best_score = eval_metrics[ckp_metric]

                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    # save best metrics
                    state = {
                        'best_epoch': epoch,
                        'best_step': (idx+1),
                        f'best_{ckp_metric}': best_score,
                    }
                    state.update(eval_results)
                    os.makedirs(savedir, exist_ok=True)
                    json.dump(state, open(os.path.join(savedir, 'forecasting_best_results.json'), 'w'),
                              indent='\t', cls=Float32Encoder)

                    # save best model
                    torch.save(model.state_dict(), os.path.join(savedir, 'best_model.pt'))
                    _logger.info('Best {0} {1:6.6f} to {2:6.6f}'.format(ckp_metric.upper(), prev, best_score))
                    _logger.info("\n Saved best model")
                best_state = state

            # early stopping
            early_stopping(eval_metrics.get(early_stopping_metric, eval_metrics.get('loss', np.inf)))
            if early_stopping.early_stop:
                _logger.info(" Early stopping triggered")
                break

        # ====== (7) 러닝레이트 스케줄 ======
        adjust_learning_rate(optimizer, epoch + 1, lradj, learning_rate)

    # ====== (8) 최종 저장 ======
    _logger.info('Best Metric: {0:6.6f} (step {1:})\n'.format(
        best_state.get(f'best_{ckp_metric}', best_score), best_state.get('best_step', -1))
    )

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        torch.save(model.state_dict(), os.path.join(savedir, 'latest_model.pt'))

        # latest metrics = 마지막 VALID의 metrics를 저장 (없으면 best로 대체)
        latest_metrics = eval_metrics if 'eval_metrics' in locals() else {ckp_metric: best_score}
        latest_state = {
            'best_epoch': best_state.get('best_epoch', -1),
            'best_step': best_state.get('best_step', -1),
            f'latest_{ckp_metric}': latest_metrics.get(ckp_metric, best_score),
        }
        latest_state.update({f'latest_{k}': v for k, v in latest_metrics.items()})
        json.dump(latest_state, open(os.path.join(savedir, 'forecasting_latest_results.json'), 'w'),
                  indent='\t', cls=Float32Encoder)
    _logger.info("\n🎉 Training complete for all datasets")


def test_dl(model, dataloader, criterion, accelerator: Accelerator, 
            log_interval: int, pred_len: int, label_len: int, savedir: str, model_config: dict,
            model_name: str, name: str = 'TEST', return_output: bool = False) -> dict:
    
    _logger.info(f'\n[Start {name} Evaluation]')
    
    batch_time_m = AverageMeter()
    data_time_m  = AverageMeter()
    losses_m     = AverageMeter()
    
    total_targets = []
    total_outputs = []
    
    end_time = time.time()
    model.eval()
    with torch.no_grad():
        for idx, item in enumerate(dataloader):
            data_time_m.update(time.time() - end_time)

            # ====== (1) 모델 입력 구성 ======
            x_enc, x_mark_enc, x_dec, x_mark_dec, target_ts = _prepare_batch(
                item, accelerator.device, label_len, pred_len
            )
            input_ts = x_enc  # for logging rate only

            # ====== (2) 순전파 + 손실 ======
            outputs = model(x_enc, x_mark_enc, x_dec, x_mark_dec)        # (B,pred_len,D)
            loss = criterion(outputs, target_ts)

            # ====== (3) 분산 수집 & 누적 ======
            loss = accelerator.gather(loss).mean()
            outputs, target_ts = accelerator.gather_for_metrics(
                (outputs.contiguous(), target_ts.contiguous())
            )
            losses_m.update(loss.item(), n=input_ts.size(0))

            total_outputs.append(outputs.detach().cpu().numpy())
            total_targets.append(target_ts.detach().cpu().numpy())

            # ====== (4) 로깅 ======
            batch_time_m.update(time.time() - end_time)
            end_time = time.time()
            if (idx+1) % max(1, log_interval) == 0:
                _logger.info('{name} [{:>4d}/{}] Loss: {loss.val:>6.4f} ({loss.avg:>6.4f}) '
                             'Time: {batch_time.val:.3f}s, {rate:>7.2f}/s ({batch_time.avg:.3f}s, {rate_avg:>7.2f}/s) '
                             'Data: {data_time.val:.3f} ({data_time.avg:.3f})'.format(
                             (idx+1), len(dataloader),
                             name=name, 
                             loss=losses_m, 
                             batch_time=batch_time_m,
                             rate=input_ts.size(0)/max(batch_time_m.val, 1e-9),
                             rate_avg=input_ts.size(0)/max(batch_time_m.avg, 1e-9),
                             data_time=data_time_m))

    # ====== (5) 지표 계산 & 저장 ======
    import numpy as np
    if len(total_outputs) == 0:
        # 빈 loader 대응
        preds = np.zeros((0, pred_len, getattr(model_config, 'feature_num', 1)))
        trues = np.zeros_like(preds)
    else:
        preds = np.concatenate(total_outputs, axis=0)  # (N,pred_len,D)
        trues = np.concatenate(total_targets, axis=0)  # (N,pred_len,D)

    metrics = cal_metric(preds, trues, digits=6)       # MAE/MSE/RMSE/MAPE/MSPE/RSE/CORR
    metrics['loss'] = float(losses_m.avg)

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        os.makedirs(savedir, exist_ok=True)
        with open(os.path.join(savedir, f"{model_name}_{name}_metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2, cls=Float32Encoder)

    if return_output:
        return metrics
    return metrics

    """
    목적: 시계열 예측 Task의 평가 지표 계산
    조건
    - 계산된 출력, 입력, label, score 등을 가지고, 시계열 이상탐지 metric 계산
    - 'metrics.py'의 cal_metric 함수 참고하여 작성
    - 'VALID' 시에는 reconstruction loss만 도출
    """