from sklearn.preprocessing import MinMaxScaler, StandardScaler
import numpy as np
from typing import Tuple

def apply_scaling(
    trn: np.ndarray,
    val: np.ndarray,
    tst: np.ndarray,
    scaler: str = "standard",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Train 통계로 fit → train/val/test 동일 규칙 transform
    지원: 'standard', 'minmax', 'minmax_m1p1', 'minmax_square', 'none'
    """
    s = (scaler or "none").lower()

    if s in ["none", "no", "identity"]:
        return trn, val, tst

    if s in ["standard", "std", "z"]:
        ss = StandardScaler()
        trn_s = ss.fit_transform(trn)
        val_s = ss.transform(val)
        tst_s = ss.transform(tst)
        return trn_s.astype(np.float32), val_s.astype(np.float32), tst_s.astype(np.float32)

    if s in ["minmax", "mm"]:
        mm = MinMaxScaler(feature_range=(0.0, 1.0))
        trn_s = mm.fit_transform(trn)
        val_s = mm.transform(val)
        tst_s = mm.transform(tst)
        return trn_s.astype(np.float32), val_s.astype(np.float32), tst_s.astype(np.float32)

    if s in ["minmax_m1p1", "mm_m1p1", "m1p1"]:
        mm = MinMaxScaler(feature_range=(-1.0, 1.0))
        trn_s = mm.fit_transform(trn)
        val_s = mm.transform(val)
        tst_s = mm.transform(tst)
        return trn_s.astype(np.float32), val_s.astype(np.float32), tst_s.astype(np.float32)

    if s in ["minmax_square", "mm_square", "square"]:
        mm = MinMaxScaler(feature_range=(0.0, 1.0))
        trn_s = mm.fit_transform(trn); trn_s = np.square(trn_s)
        val_s = mm.transform(val);     val_s = np.square(val_s)
        tst_s = mm.transform(tst);     tst_s = np.square(tst_s)
        return trn_s.astype(np.float32), val_s.astype(np.float32), tst_s.astype(np.float32)

    # 미지정/오타 → 스케일링 없이 반환
    return trn, val, tst
