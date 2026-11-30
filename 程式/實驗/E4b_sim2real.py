"""E4b：用模擬變暗的 COCO 訓練預警器，拿到真實低光（ExDark）還準不準？

1. 偵測表現：COCO 正常光 vs COCO 模擬變暗 vs ExDark
2. 在 COCO 變暗內部（5 折）：影像品質、模型訊號各自能預測多少
3. COCO 變暗訓練 → ExDark test；和 ExDark train 訓練比較
4. 共形門檻：用 COCO 變暗校準（α = 0.10），套到 ExDark test，漏放率是否還 ≤ 0.10

用法：python E4b_sim2real.py <model>
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lowlight.common import TAB  # noqa: E402
from lowlight.evaluate import match_all  # noqa: E402
from lowlight.features import MODEL, QUALITY, model_signals  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')
model = sys.argv[1] if len(sys.argv) > 1 else 'yolov8s'
CI = pd.read_parquet(os.path.join(TAB, 'coco_images.parquet'))
CO = pd.read_parquet(os.path.join(TAB, 'coco_objects.parquet'))
CD = pd.read_parquet(os.path.join(TAB, f'det_coco_{model}.parquet'))
CQ = pd.read_parquet(os.path.join(TAB, 'coco_quality.parquet'))

tabs = {}
for v in ('normal', 'dark'):
    I = CI.assign(image=CI.image + f'_{v}')
    O = CO.assign(image=CO.image + f'_{v}')
    objs, imgs = match_all(I, O, CD)
    S = model_signals(CD, I)
    imgs = imgs.drop(columns=['n_det']).merge(S, on='image').merge(CQ, on='image')
    imgs['src'] = imgs.image.str.split('_').str[0]  # 原始影像編號，交叉驗證分組用
    tabs[v] = (objs, imgs)

ex = pd.read_parquet(os.path.join(TAB, f'img_{model}.parquet')).drop(columns=['n_det']).merge(
    pd.read_parquet(os.path.join(TAB, 'quality.parquet')), on='image').merge(
    pd.read_parquet(os.path.join(TAB, f'signals_{model}.parquet')), on='image')
exo = pd.read_parquet(os.path.join(TAB, f'obj_{model}.parquet'))

LOGC = ['noise_sigma', 'blur_lapvar', 'grad_mean', 'n_det', 'n_mid', 'flip_ndiff', 'scale_ndiff', 'sat_frac', 'dark_frac']


def prep(d):
    d = d.copy()
    for c in LOGC:
        d[c] = np.log(d[c] + (1e-4 if c in ('noise_sigma', 'blur_lapvar', 'grad_mean', 'sat_frac', 'dark_frac') else 1))
    return d


cn, cd_, exp = prep(tabs['normal'][1]), prep(tabs['dark'][1]), prep(ex)
out = [f'模型 {model}；COCO 影像 {len(CI)} 張（12 類、物體相對面積 ≥ 0.002）']
r1 = []
for name, (o, i) in (('COCO 正常光', tabs['normal']), ('COCO 模擬變暗', tabs['dark'])):
    r1.append(dict(資料=name, 張數=len(i), 物體召回率=o.detected.mean(), 影像失敗率=i.fail.mean(), 平均亮度=i.lum_mean.mean()))
r1.append(dict(資料='ExDark（真實低光）', 張數=len(ex), 物體召回率=exo.detected.mean(), 影像失敗率=ex.fail.mean(), 平均亮度=ex.lum_mean.mean()))
out.append('\n1. 偵測表現\n' + pd.DataFrame(r1).round(3).to_string(index=False))
dk = tabs['dark'][1]
b = pd.qcut(np.log(dk.k), 4, labels=['最暗', '暗', '中', '較亮'])
out.append('模擬變暗依曝光倍率四等分的失敗率：' + '、'.join(f'{k} {v:.3f}' for k, v in dk.groupby(b, observed=True).fail.mean().items()))


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))


r2 = []
for name, cols in (('影像品質', QUALITY), ('模型訊號', MODEL), ('合併', QUALITY + MODEL)):
    p = cross_val_predict(lr(), cd_[cols], cd_.fail, cv=GroupKFold(5), groups=cd_.src, method='predict_proba')[:, 1]
    r2.append(dict(特徵=name, COCO變暗內部_AUROC=roc_auc_score(cd_.fail, p)))
out.append('\n2. COCO 變暗內部（5 折交叉驗證）\n' + pd.DataFrame(r2).round(3).to_string(index=False))

tr, va, te = (exp[exp.split == s] for s in ('train', 'val', 'test'))
cmix = pd.concat([cn, cd_])
r3 = []
for name, cols in (('影像品質', QUALITY), ('模型訊號', MODEL), ('合併', QUALITY + MODEL)):
    for src, d in (('COCO 變暗', cd_), ('COCO 正常＋變暗', cmix), ('ExDark train', tr)):
        m = lr().fit(d[cols], d.fail)
        r3.append(dict(特徵=name, 訓練資料=src, ExDark_test_AUROC=roc_auc_score(te.fail, m.predict_proba(te[cols])[:, 1])))
out.append('\n3. 在 ExDark test 的 AUROC\n' + pd.DataFrame(r3).round(3).to_string(index=False))


def tau(p, y, a):
    s = np.sort(p[y == 1])
    return s[int(np.floor(a * (len(s) + 1))) - 1]


r4 = []
yt = te.fail.to_numpy()
for src, d_fit, d_cal in (('COCO 變暗', cd_, cd_), ('ExDark train／val', tr, va)):
    m = lr().fit(d_fit[MODEL], d_fit.fail)
    if src == 'COCO 變暗':  # 校準集要和訓練集分開：COCO 對半
        idx = np.random.default_rng(0).permutation(len(cd_))
        a_, b_ = cd_.iloc[idx[:len(idx) // 2]], cd_.iloc[idx[len(idx) // 2:]]
        m = lr().fit(a_[MODEL], a_.fail)
        d_cal = b_
    pc = m.predict_proba(d_cal[MODEL])[:, 1]
    pt = m.predict_proba(te[MODEL])[:, 1]
    for a in (0.05, 0.10, 0.20):
        t = tau(pc, d_cal.fail.to_numpy(), a)
        r4.append(dict(校準資料=src, α=a, ExDark漏放率=((pt < t) & (yt == 1)).sum() / yt.sum(), 複查比例=(pt >= t).mean()))
out.append('\n4. 共形門檻換資料後的漏放率（ExDark test）\n' + pd.DataFrame(r4).round(3).to_string(index=False))
txt = '\n'.join(out)
open(os.path.join(TAB, f'E4b_結果_{model}.txt'), 'w', encoding='utf-8').write(txt)
print(txt)
