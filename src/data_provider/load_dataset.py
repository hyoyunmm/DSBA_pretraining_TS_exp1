from torch.utils.data import Dataset
import pandas as pd
import os
import numpy as np
from pathlib import Path
from datetime import timedelta
from utils.timefeatures import time_features
import dateutil
import pdb
from omegaconf import OmegaConf

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from utils.timefeatures import time_features_from_date

## 
from typing import Tuple, List, Union

def _resolve_csv_path(datadir: str, dataname: str) -> str:
    a = os.path.join(datadir, f"{dataname}.csv")
    b = os.path.join(datadir, dataname, f"{dataname}.csv")
    if os.path.exists(a): return a
    if os.path.exists(b): return b
    raise FileNotFoundError(f"Cannot find CSV for {dataname} under {datadir}")

def _parse_time_embedding(time_embedding: Union[List, str]) -> str:
    # [0,'d'] -> 'none' / [1,'h'] -> 'h' / 문자열 'none'|'h'|'d'|'m' 도 허용
    if isinstance(time_embedding, (list, tuple)):
        use = int(time_embedding[0]) if time_embedding else 0
        gran = str(time_embedding[1]).lower() if len(time_embedding) > 1 else 'd'
        return gran if use else 'none'
    if isinstance(time_embedding, str):
        s = time_embedding.lower()
        return s if s in ['none','h','d','m'] else 'none'
    return 'none'

def _time_features(dt: pd.Series, mode: str) -> np.ndarray:
    if mode == 'none':
        return np.zeros((len(dt), 0), dtype=np.float32)

    dt = pd.to_datetime(dt)
    out = []
    def sincos(x, base):
        x = 2*np.pi*x/base
        return np.sin(x), np.cos(x)

    if mode == 'h':           # hour-of-day + day-of-week (4개)
        hs, hc  = sincos(dt.dt.hour, 24)
        dws, dwc= sincos(dt.dt.dayofweek, 7)
        out += [hs, hc, dws, dwc]
    elif mode == 'd':         # day-of-year + day-of-week (4개)
        doy    = (dt.dt.dayofyear - 1).clip(lower=0)  # 윤년 안전
        dys,dyc= sincos(doy, 366)
        dws,dwc= sincos(dt.dt.dayofweek, 7)
        out += [dys, dyc, dws, dwc]
    elif mode == 'm':         # minute-of-hour + hour-of-day (4개)
        ms, mc = sincos(dt.dt.minute, 60)
        hs, hc = sincos(dt.dt.hour, 24)
        out += [ms, mc, hs, hc]
    else:
        return np.zeros((len(dt), 0), dtype=np.float32)

    return np.stack(out, axis=1).astype(np.float32)  # (T,4)

def load_dataset(
    datadir: str,
    dataname: str,
    split_rate: List[float],           # [0.7,0.1,0.2]
    time_embedding: Union[List, str],  # [0,'d'] | 'none'|'h'|'d'|'m'
    del_feature: List[str] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    반환:
      trn, trn_ts, val, val_ts, tst, tst_ts, var
      - *: float32 numpy arrays
      - var: 피처 수(D)
    """
    path = _resolve_csv_path(datadir, dataname)
    df   = pd.read_csv(path)

    mode = _parse_time_embedding(time_embedding)
    if 'date' in df.columns:
        ts = _time_features(df['date'], mode=mode)   # (T,K)
        df = df.drop(columns=['date'])
    else:
        ts = np.zeros((len(df), 0), dtype=np.float32)

    if del_feature:
        drop_cols = [c for c in del_feature if c in df.columns]
        if drop_cols:
            df = df.drop(columns=drop_cols)

    # 숫자형만 사용
    df   = df.select_dtypes(include=['number']).astype(np.float32)
    data = df.to_numpy()                                # (T,D)
    var  = data.shape[1]
    T    = len(df)

    # 시간 순 분할
    t_tr = int(T * split_rate[0])
    t_va = t_tr + int(T * split_rate[1])

    trn, trn_ts = data[:t_tr], ts[:t_tr]
    val, val_ts = data[t_tr:t_va], ts[t_tr:t_va]
    tst, tst_ts = data[t_va:],    ts[t_va:]

    return trn, trn_ts, val, val_ts, tst, tst_ts, var
