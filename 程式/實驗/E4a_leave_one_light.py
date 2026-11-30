"""E4a：換一種沒看過的光線，預警器還準不準？

對每種光線 L：用 train 中「不是 L」的影像訓練，在 test 中 L 的影像評估；
和「用全部 train 訓練」在同一批影像的表現比較。預警器：模型訊號＋邏輯斯。
另檢查共形門檻（val 中不是 L 的失敗影像校準，α = 0.10）在 L 上的漏放率。

用法：python E4a_leave_one_light.py <model>
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lowlight.common import LIGHT_ORDER, TAB  # noqa: E402
from lowlight.features import MODEL  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')
model = sys.argv[1] if len(sys.argv) > 1 else 'yolov8s'
df = pd.read_parquet(os.path.join(TAB, f'img_{model}.parquet')).drop(columns=['n_det']).merge(
    pd.read_parquet(os.path.join(TAB, f'signals_{model}.parquet')), on='image')
for c in ['n_det', 'n_mid', 'flip_ndiff', 'scale_ndiff']:
    df[c] = np.log(df[c] + 1)


def fit(d):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(d[MODEL], d.fail)


def tau(p, y, a=0.10):
    s = np.sort(p[y == 1])
    k = int(np.floor(a * (len(s) + 1)))
    return s[k - 1]


tr, va, te = (df[df.split == s] for s in ('train', 'val', 'test'))
full = fit(tr)
t_full = tau(full.predict_proba(va[MODEL])[:, 1], va.fail.to_numpy())
rows = []
for L in LIGHT_ORDER:
    tl = te[te.light == L]
    if tl.fail.nunique() < 2:
        continue
    m = fit(tr[tr.light != L])
    vv = va[va.light != L]
    t_lo = tau(m.predict_proba(vv[MODEL])[:, 1], vv.fail.to_numpy())
    p_lo, p_full = m.predict_proba(tl[MODEL])[:, 1], full.predict_proba(tl[MODEL])[:, 1]
    y = tl.fail.to_numpy()
    rows.append(dict(光線=L, 測試張數=len(tl), 訓練中該類張數=int((tr.light == L).sum()),
                     AUROC_沒看過=roc_auc_score(y, p_lo), AUROC_看過=roc_auc_score(y, p_full),
                     漏放率_沒看過=((p_lo < t_lo) & (y == 1)).sum() / y.sum(),
                     漏放率_看過=((p_full < t_full) & (y == 1)).sum() / y.sum(),
                     平均預測_沒看過=p_lo.mean(), 實際失敗率=y.mean()))
R = pd.DataFrame(rows)
R['AUROC差'] = R.AUROC_沒看過 - R.AUROC_看過
txt = (f'模型 {model}；預警器 模型訊號＋邏輯斯；α = 0.10\n\n' + R.round(3).to_string(index=False) +
       f'\n\nAUROC 差的平均 {R.AUROC差.mean():+.4f}，最大下降 {R.AUROC差.min():+.4f}（{R.loc[R.AUROC差.idxmin(), "光線"]}）')
open(os.path.join(TAB, f'E4a_結果_{model}.txt'), 'w', encoding='utf-8').write(txt)
print(txt)
