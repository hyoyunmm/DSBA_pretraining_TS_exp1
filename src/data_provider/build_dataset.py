import numpy as np

##
from typing import Dict
import torch
from torch.utils.data import Dataset

class BuildDataset(Dataset):
    """
    슬라이딩 윈도우로 (x,y) 생성
      x: (seq_len, D)
      y: (pred_len, D)
      x_mark_enc: (seq_len, K)
      x_mark_dec: (label_len+pred_len, K)  # label_len=0이면 (pred_len, K)
    """
    def __init__(self,
                 series: np.ndarray,   # (T,D)
                 ts: np.ndarray,       # (T,K)
                 seq_len: int,
                 label_len: int,
                 pred_len: int,
                 stride: int = 1):
        self.series    = series.astype(np.float32)
        self.ts        = ts.astype(np.float32)
        self.seq_len   = int(seq_len)
        self.label_len = int(label_len)
        self.pred_len  = int(pred_len)
        self.stride    = int(stride)

        T = self.series.shape[0]
        # 유효 시작 인덱스 개수
        self.valid = max(0, T - (self.seq_len + self.pred_len) + 1)

    def __len__(self):
        # stride 적용
        return (self.valid + self.stride - 1) // self.stride

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        # 시작/끝 인덱스
        s  = i * self.stride
        e  = s + self.seq_len
        pe = e + self.pred_len

        x  = self.series[s:e]        # (L,D)
        y  = self.series[e:pe]       # (pred_len,D)

        x_m = self.ts[s:e]           # (L,K)
        d0  = max(e - self.label_len, s)  # label_len==0이면 d0 == e
        y_m = self.ts[d0:pe]         # (label_len+pred_len,K) or (pred_len,K)

        return {
            'x': torch.from_numpy(x),
            'y': torch.from_numpy(y),
            'x_mark_enc': torch.from_numpy(x_m),
            'x_mark_dec': torch.from_numpy(y_m),
        }
