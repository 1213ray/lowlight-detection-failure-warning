"""完整版分析：框穩定度（BoS）、微調過的 YOLO 對照、去雜訊（E6）。

1. BoS：模型訊號 vs 模型訊號＋BoS vs 只有 BoS，測試集 AUROC，成對 bootstrap 2,000 次。
2. 微調對照：yolov8s（COCO 預訓練）vs yolov8s_ft（ExDark 訓練集微調）。
   - 測試集的 mAP50、物體召回率、影像失敗率
   - 預警器：微調模型看過訓練集，所以兩個模型都改成「val 建模、test 評估」，公平比較
3. 去雜訊：測試集 none／高斯／向量 ROF
   - 物體召回率、影像失敗率（成對：McNemar）
   - 預警器校準：用未去雜訊的訓練集建好的預警器（影像品質＋模型訊號），直接套到去雜訊後的特徵，
     看 AUROC、ECE、平均預測失敗率 vs 實際失敗率
用法（統計環境）：python F3_analysis.py
輸出：結果/表/F3_*.csv、F3_結果.txt；結果/圖/F3_完整版.png
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lowlight.common import FIG, TAB  # noqa: E402
from lowlight.evaluate import ap_by_class, match_all  # noqa: E402
from lowlight.features import MODEL, QUALITY, model_signals  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')
plt.rcParams['font.family'] = ['Microsoft JhengHei', 'sans-serif']
OUT = []
LOG = ['noise_sigma', 'blur_lapvar', 'grad_mean', 'n_det', 'n_mid', 'flip_ndiff', 'scale_ndiff', 'sat_frac', 'dark_frac']
BOS = ['bos_iou', 'bos_keep', 'bos_ndiff']


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s)
    OUT.append(s)


def prep(df):
    df = df.copy()
    for c in LOG:
        if c in df:
            df[c] = np.log(df[c] + (1e-4 if c in ('noise_sigma', 'blur_lapvar', 'grad_mean', 'sat_frac', 'dark_frac') else 1))
    if 'bos_ndiff' in df:
        df['bos_ndiff'] = np.log(df['bos_ndiff'] + 1)
    return df


def clf(algo):
    if algo == '邏輯斯':
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                          random_state=0)


def ece(y, p, k=10):
    b = np.minimum((p * k).astype(int), k - 1)
    return sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(k) if (b == i).any())


def boot_diff(y, a, b, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    d = np.array(d)
    return roc_auc_score(y, a) - roc_auc_score(y, b), np.percentile(d, 2.5), np.percentile(d, 97.5)


I = pd.read_parquet(os.path.join(TAB, 'images.parquet'))
I = I[(I.exif_orient == 1) & (I.n_obj > 0)].copy()
O = pd.read_parquet(os.path.join(TAB, 'objects.parquet'))
O = O[O.image.isin(set(I.image))]
Q = pd.read_parquet(os.path.join(TAB, 'quality.parquet'))

# ---------------- 1. BoS ----------------
say('== 1. 框穩定度（BoS）==')
img = pd.read_parquet(os.path.join(TAB, 'img_yolov8s.parquet')).drop(columns=['n_det'])
M = pd.read_parquet(os.path.join(TAB, 'signals_yolov8s.parquet'))
Bs = pd.read_parquet(os.path.join(TAB, 'bos_yolov8s.parquet'))
df = prep(img.merge(Q, on='image').merge(M, on='image').merge(Bs, on='image'))
tr, te = df[df.split == 'train'], df[df.split == 'test']
y = te.fail.to_numpy()
rows, P = [], {}
for name, cols in {'模型訊號': MODEL, '只有 BoS': BOS, '模型訊號＋BoS': MODEL + BOS, '全部（品質＋訊號＋BoS）': QUALITY + MODEL + BOS}.items():
    for algo in ('邏輯斯', '梯度提升'):
        c = clf(algo).fit(tr[cols], tr.fail)
        p = c.predict_proba(te[cols])[:, 1]
        P[(name, algo)] = p
        rows.append(dict(特徵=name, 方法=algo, AUROC=roc_auc_score(y, p)))
R1 = pd.DataFrame(rows)
for algo in ('邏輯斯', '梯度提升'):
    d, lo, hi = boot_diff(y, P[('模型訊號＋BoS', algo)], P[('模型訊號', algo)])
    R1.loc[(R1.特徵 == '模型訊號＋BoS') & (R1.方法 == algo), '相對模型訊號的差'] = f'{d:+.3f}（{lo:+.3f}～{hi:+.3f}）'
say(R1.round(3).to_string(index=False))
say('BoS 和失敗的相關（Spearman，測試集）：',
    ', '.join(f'{c} {stats.spearmanr(te[c], te.fail)[0]:+.3f}' for c in BOS))
R1.to_csv(os.path.join(TAB, 'F3_BoS.csv'), index=False, encoding='utf-8-sig')

# ---------------- 2. 微調對照 ----------------
say('\n== 2. COCO 預訓練 vs ExDark 微調（測試集）==')
rows = []
pred_rows = []
for m in ('yolov8s', 'yolov8s_ft'):
    D = pd.read_parquet(os.path.join(TAB, f'det_exdark_{m}.parquet'))
    It, Ot = I[I.split == 'test'], O[O.image.isin(set(I[I.split == 'test'].image))]
    Dt = D[D.image.isin(set(It.image))]
    objs, imgs = match_all(It, Ot, Dt)
    ap = ap_by_class(It, Ot, Dt)
    ap_mean = float(np.nanmean(list(ap.values()))) if isinstance(ap, dict) else float(np.nanmean(ap['AP'] if 'AP' in ap else ap.iloc[:, -1]))
    rows.append(dict(模型=m, mAP50=ap_mean, 物體召回率=objs.detected.mean(), 影像失敗率=imgs.fail.mean(),
                     每張誤檢=imgs.n_fp.mean()))
    # 預警器：val 建模、test 評估
    Mm = pd.read_parquet(os.path.join(TAB, f'signals_{m}.parquet'))
    im_all = pd.read_parquet(os.path.join(TAB, f'img_{m}.parquet')).drop(columns=['n_det'])
    d2 = prep(im_all.merge(Q, on='image').merge(Mm, on='image'))
    va2, te2 = d2[d2.split == 'val'], d2[d2.split == 'test']
    for name, cols in {'影像品質': QUALITY, '模型訊號': MODEL, '合併': QUALITY + MODEL}.items():
        c = clf('邏輯斯').fit(va2[cols], va2.fail)
        p = c.predict_proba(te2[cols])[:, 1]
        pred_rows.append(dict(模型=m, 特徵=name, AUROC=roc_auc_score(te2.fail, p), 失敗率=te2.fail.mean()))
R2 = pd.DataFrame(rows)
R2p = pd.DataFrame(pred_rows)
say(R2.round(3).to_string(index=False))
say('預警器（邏輯斯，val 建模、test 評估）：')
say(R2p.pivot(index='特徵', columns='模型', values='AUROC').round(3).to_string())
R2.to_csv(os.path.join(TAB, 'F3_微調對照.csv'), index=False, encoding='utf-8-sig')
R2p.to_csv(os.path.join(TAB, 'F3_微調對照_預警器.csv'), index=False, encoding='utf-8-sig')
log = os.path.join(TAB, 'F1_訓練紀錄.csv')
if os.path.exists(log):
    L = pd.read_csv(log)
    L.columns = [c.strip() for c in L.columns]
    say(f'微調訓練：{len(L)} 個 epoch；val mAP50 最高 {L["metrics/mAP50(B)"].max():.3f}（第 {int(L["metrics/mAP50(B)"].idxmax()) + 1} 個 epoch）')

# ---------------- 3. 去雜訊 ----------------
say('\n== 3. 去雜訊（測試集）==')
It = I[I.split == 'test']
Ot = O[O.image.isin(set(It.image))]
base_det = pd.read_parquet(os.path.join(TAB, 'det_exdark_yolov8s.parquet'))
dets = {'none': base_det[base_det.image.isin(set(It.image))]}
quals = {'none': Q[Q.image.isin(set(It.image))]}
for meth in ('gaussian', 'rof'):
    dets[meth] = pd.read_parquet(os.path.join(TAB, f'det_test_{meth}_yolov8s.parquet'))
    quals[meth] = pd.read_parquet(os.path.join(TAB, f'quality_test_{meth}.parquet'))
# 預警器：未去雜訊的訓練集建模
trd = df[df.split == 'train']
pred = clf('邏輯斯').fit(trd[QUALITY + MODEL], trd.fail)
fails, rows = {}, []
for meth, D in dets.items():
    objs, imgs = match_all(It, Ot, D)
    fails[meth] = imgs.set_index('image').fail
    sig = model_signals(D, It[['image', 'w', 'h']])
    dd = prep(imgs.drop(columns=['n_det']).merge(quals[meth], on='image').merge(sig, on='image'))
    p = pred.predict_proba(dd[QUALITY + MODEL])[:, 1]
    yy = dd.fail.to_numpy()
    rows.append(dict(去雜訊=meth, 物體召回率=objs.detected.mean(), 影像失敗率=yy.mean(), 預警AUROC=roc_auc_score(yy, p),
                     平均預測失敗率=p.mean(), ECE=ece(yy, p)))
R3 = pd.DataFrame(rows)
for meth in ('gaussian', 'rof'):
    a, b = fails['none'], fails[meth]
    j = a.index.intersection(b.index)
    a, b = a[j], b[j]
    n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
    pm = stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    R3.loc[R3.去雜訊 == meth, 'McNemar'] = f'變差 {n01}、變好 {n10}，p = {pm:.3g}'
say(R3.round(3).to_string(index=False))
R3.to_csv(os.path.join(TAB, 'F3_去雜訊.csv'), index=False, encoding='utf-8-sig')

with open(os.path.join(TAB, 'F3_結果.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(OUT) + '\n')

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
r = R1[R1.方法 == '邏輯斯']
ax[0].barh(r.特徵, r.AUROC, color='#3b78c2')
ax[0].set_xlim(0.5, 0.9)
ax[0].set_title('BoS：預警 AUROC（邏輯斯）')
x = np.arange(3)
for k, m in enumerate(('yolov8s', 'yolov8s_ft')):
    v = R2p[R2p.模型 == m].set_index('特徵').loc[['影像品質', '模型訊號', '合併'], 'AUROC']
    ax[1].bar(x + (k - .5) * .38, v, .38, label='COCO 預訓練' if m == 'yolov8s' else 'ExDark 微調')
ax[1].set_xticks(x, ['影像品質', '模型訊號', '合併'])
ax[1].set_ylim(0.5, 0.9)
ax[1].legend(fontsize=8)
ax[1].set_title('微調後還預測得到嗎（val 建模）')
ax[2].bar(R3.去雜訊, R3.影像失敗率, color='#bbbbbb', label='實際失敗率')
ax[2].plot(R3.去雜訊, R3.平均預測失敗率, 'o-', c='#d1495b', label='預警器預測的平均')
ax[2].set_title('去雜訊後：失敗率與預警校準')
ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'F3_完整版.png'), dpi=150)
print('完成')
