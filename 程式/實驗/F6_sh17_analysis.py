"""完整版 E7 分析：預警器能不能用在少數類別（背心、安全帽）。

1. 類別對應：轉載資料的類別名稱是 '0'–'16'，不保證和官方編號相同，所以用原圖版本的偵測結果
   （同位置 IoU ≥ 0.5 的框）算混淆表，每個標註類別對到最常出現的模型類別。
2. 每個樣本（影像 × 版本）：
   - fail_person：至少漏掉一個人（有人時才定義）
   - fail_ppe：至少漏掉一個安全帽或背心（有安全帽或背心時才定義）
3. 預警器（邏輯斯；影像品質＋模型訊號）：依原圖檔名分兩半（同一張的三個版本放同一半），
   A 半建模、B 半評估：
   - 預測人的失敗、預測安全裝備的失敗
   - 交叉：用「人的失敗」訓練的預警器，拿去預測安全裝備的失敗
   - 移植：ExDark 訓練集建好的預警器，直接用在 SH17
   用兩半交叉預測（A→B、B→A）讓每個樣本都有預測；AUROC 附 bootstrap 95% 信賴區間（以原圖檔名為單位重抽），
   另外在同一變暗程度內算 AUROC，避免只是在分辨「原圖或變暗」。
用法（統計環境）：python F6_sh17_analysis.py
輸出：結果/表/F6_*.csv、F6_結果.txt；結果/圖/F6_SH17.png
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lowlight.common import FIG, TAB, greedy_match, iou_matrix  # noqa: E402
from lowlight.features import MODEL, QUALITY, model_signals  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')
plt.rcParams['font.family'] = ['Microsoft JhengHei', 'sans-serif']
OUT = []
LOG = ['noise_sigma', 'blur_lapvar', 'grad_mean', 'n_det', 'n_mid', 'flip_ndiff', 'scale_ndiff', 'sat_frac', 'dark_frac']
NAMES = {0: 'person', 10: 'helmet', 16: 'safety-vest'}


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s)
    OUT.append(s)


def prep(df):
    df = df.copy()
    for c in LOG:
        df[c] = np.log(df[c] + (1e-4 if c in ('noise_sigma', 'blur_lapvar', 'grad_mean', 'sat_frac', 'dark_frac') else 1))
    return df


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))


def auc_ci(y, p, groups, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(B):
        s = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if y[s].min() == y[s].max():
            continue
        vals.append(roc_auc_score(y[s], p[s]))
    return roc_auc_score(y, p), np.percentile(vals, 2.5), np.percentile(vals, 97.5)


O = pd.read_parquet(os.path.join(TAB, 'sh17_objects.parquet'))
D = pd.read_parquet(os.path.join(TAB, 'det_sh17.parquet'))
S = pd.read_parquet(os.path.join(TAB, 'sh17_images.parquet'))
Q = pd.read_parquet(os.path.join(TAB, 'sh17_quality.parquet')).rename(columns={'sample': 'image'})

# 1. 類別對應
d0 = D[(D['pass'] == 'orig') & (D.conf >= 0.25) & D.image.str.endswith('|orig')]
conf_rows = []
for fn, g in O.groupby('file_name'):
    d = d0[d0.image == f'{fn}|orig']
    if len(d) == 0:
        continue
    M = iou_matrix(g[['x0', 'y0', 'x1', 'y1']].to_numpy(float), d[['x0', 'y0', 'x1', 'y1']].to_numpy(float))
    for k, lab in enumerate(g.label):
        j = M[k].argmax()
        if M[k, j] >= 0.5:
            conf_rows.append((lab, int(d.coco_cls.iat[j])))
C = pd.crosstab(pd.Series([a for a, _ in conf_rows], name='標註類別'), pd.Series([b for _, b in conf_rows], name='模型類別'))
mapping = C.idxmax(1).to_dict()
purity = (C.max(1) / C.sum(1)).round(3).to_dict()
say('== 1. 類別對應（標註名稱 → 模型類別編號，括號是一致比例）==')
say(', '.join(f'{k}→{v}（{purity[k]}）' for k, v in sorted(mapping.items(), key=lambda x: int(x[0]))))
O['cls'] = O.label.map(mapping)

# 2. 每個樣本的失敗
dd = D[(D['pass'] == 'orig') & (D.conf >= 0.25)]
dg = dict(tuple(dd.groupby('image')))
og = dict(tuple(O.groupby('file_name')))
rows = []
for r in S.itertuples():
    g = og.get(r.file_name)
    det = dg.get(r.sample)
    row = dict(image=r.sample, file_name=r.file_name, version=r.version, k=r.k)
    for cid, nm in NAMES.items():
        gg = g[g.cls == cid] if g is not None else None
        if gg is None or len(gg) == 0:
            row[f'n_{nm}'], row[f'miss_{nm}'] = 0, 0
            continue
        gt = gg[['x0', 'y0', 'x1', 'y1']].to_numpy(float)
        if det is None:
            hit = -np.ones(len(gt))
        else:
            dsel = det[det.coco_cls == cid]
            _, hit, _ = greedy_match(gt, np.full(len(gt), cid), dsel[['x0', 'y0', 'x1', 'y1']].to_numpy(float),
                                     dsel.coco_cls.to_numpy(), dsel.conf.to_numpy())
        row[f'n_{nm}'], row[f'miss_{nm}'] = len(gt), int((hit < 0).sum())
    rows.append(row)
F = pd.DataFrame(rows)
F['fail_person'] = np.where(F.n_person > 0, (F.miss_person > 0).astype(float), np.nan)
n_ppe = F.n_helmet + F['n_safety-vest']
F['fail_ppe'] = np.where(n_ppe > 0, ((F.miss_helmet + F['miss_safety-vest']) > 0).astype(float), np.nan)
say('\n== 2. 偵測表現（物體召回率）==')
rec = []
for v, g in F.groupby('version'):
    rec.append(dict(版本=v,
                    **{nm: 1 - g[f'miss_{nm}'].sum() / max(g[f'n_{nm}'].sum(), 1) for nm in NAMES.values()},
                    人的失敗率=g.fail_person.mean(), 安全裝備失敗率=g.fail_ppe.mean()))
R0 = pd.DataFrame(rec)
say(R0.round(3).to_string(index=False))
say(f'標註數（每個版本）：人 {int(F[F.version == "orig"].n_person.sum())}、安全帽 {int(F[F.version == "orig"].n_helmet.sum())}、'
    f'背心 {int(F[F.version == "orig"]["n_safety-vest"].sum())}')

# 3. 預警器
sig = model_signals(D, pd.DataFrame(dict(image=S['sample'], w=640, h=640)))
X = prep(F.merge(Q, on='image').merge(sig, on='image'))
rng = np.random.default_rng(7)
ufn = X.file_name.unique()
half = dict(zip(ufn, rng.random(len(ufn)) < 0.5))
X['half'] = X.file_name.map(half)
A, Bh = X[X.half], X[~X.half]
cols = QUALITY + MODEL
res = []


def crossfit(target_tr, target_te, feats=cols):
    """兩半交叉：A 建模預測 B、B 建模預測 A，合併成每個樣本一個預測。"""
    out = []
    for tr_half, te_half in ((A, Bh), (Bh, A)):
        tr = tr_half.dropna(subset=[target_tr])
        te = te_half.dropna(subset=[target_te]).copy()
        m = lr().fit(tr[feats], tr[target_tr])
        te['p'] = m.predict_proba(te[feats])[:, 1]
        out.append(te)
    return pd.concat(out)


def fit_eval(train, target_tr, test, target_te, name, feats=cols):
    te = crossfit(target_tr, target_te, feats)
    row = dict(預警器=name, 評估目標=target_te, n=len(te), 失敗率=te[target_te].mean())
    a, lo, hi = auc_ci(te[target_te].to_numpy(), te.p.to_numpy(), te.file_name.to_numpy())
    row.update(AUROC全部=a, 低=lo, 高=hi)
    for v, g in te.groupby('version'):
        y = g[target_te].to_numpy()
        row[f'AUROC_{v}'] = roc_auc_score(y, g.p) if min(y.sum(), (1 - y).sum()) >= 5 else np.nan  # 少數類少於 5 張不算
    res.append(row)


fit_eval(A, 'fail_person', Bh, 'fail_person', 'SH17：預測人的失敗')
fit_eval(A, 'fail_ppe', Bh, 'fail_ppe', 'SH17：預測安全裝備的失敗')
fit_eval(A, 'fail_person', Bh, 'fail_ppe', '交叉：用人的失敗訓練')
fit_eval(A, 'fail_ppe', Bh, 'fail_ppe', 'SH17：只用模型訊號', feats=MODEL)
fit_eval(A, 'fail_ppe', Bh, 'fail_ppe', 'SH17：只用影像品質', feats=QUALITY)

# 移植：ExDark 訓練集的預警器
img = pd.read_parquet(os.path.join(TAB, 'img_yolov8s.parquet')).drop(columns=['n_det'])
Qe = pd.read_parquet(os.path.join(TAB, 'quality.parquet'))
Me = pd.read_parquet(os.path.join(TAB, 'signals_yolov8s.parquet'))
E = prep(img.merge(Qe, on='image').merge(Me, on='image'))
Etr = E[E.split == 'train']
me = lr().fit(Etr[cols], Etr.fail)
for tgt in ('fail_person', 'fail_ppe'):
    te = X.dropna(subset=[tgt]).copy()
    te['p'] = me.predict_proba(te[cols])[:, 1]
    row = dict(預警器='移植：ExDark 訓練的預警器', 評估目標=tgt, n=len(te), 失敗率=te[tgt].mean())
    a, lo, hi = auc_ci(te[tgt].to_numpy(), te.p.to_numpy(), te.file_name.to_numpy())
    row.update(AUROC全部=a, 低=lo, 高=hi)
    for v, g in te.groupby('version'):
        y = g[tgt].to_numpy()
        row[f'AUROC_{v}'] = roc_auc_score(y, g.p) if min(y.sum(), (1 - y).sum()) >= 5 else np.nan  # 少數類少於 5 張不算
    res.append(row)
R = pd.DataFrame(res)
say('\n== 3. 預警器（兩半交叉預測；AUROC全部附 95% CI，另列同一變暗程度內的 AUROC，少數類少於 5 張不算）==')
say(R.round(3).to_string(index=False))
R.to_csv(os.path.join(TAB, 'F6_預警器.csv'), index=False, encoding='utf-8-sig')
R0.to_csv(os.path.join(TAB, 'F6_偵測.csv'), index=False, encoding='utf-8-sig')
C.to_csv(os.path.join(TAB, 'F6_類別對應混淆表.csv'), encoding='utf-8-sig')
with open(os.path.join(TAB, 'F6_結果.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(OUT) + '\n')

fig, ax = plt.subplots(figsize=(8, 3.8))
y = np.arange(len(R))
ax.errorbar(R.AUROC全部, y, xerr=[R.AUROC全部 - R.低, R.高 - R.AUROC全部], fmt='o', c='#d1495b', capsize=3, label='全部版本')
for v, mk in (('orig', 's'), ('dark1', '^'), ('dark2', 'v')):
    if f'AUROC_{v}' in R:
        ax.scatter(R[f'AUROC_{v}'], y, marker=mk, s=25, label={'orig': '只看原圖', 'dark1': '只看輕度變暗', 'dark2': '只看中度變暗'}[v])
ax.legend(fontsize=7)
ax.set_yticks(y, [f'{a}（{"人" if b == "fail_person" else "安全裝備"}）' for a, b in zip(R.預警器, R.評估目標)])
ax.axvline(0.5, ls='--', c='grey', lw=1)
ax.set_xlabel('AUROC（兩半交叉預測）')
ax.set_title('SH17 模擬變暗：預警器用在安全裝備')
ax.invert_yaxis()
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'F6_SH17.png'), dpi=150)
print('完成')

# 4. 校準：ExDark 訓練的預警器給的失敗機率，和實際的人／安全裝備失敗率比
cal = []
for v, g in X.groupby('version'):
    p = me.predict_proba(g[cols])[:, 1]
    for tgt, nm in (('fail_person', '人'), ('fail_ppe', '安全裝備')):
        ok = g[tgt].notna().to_numpy()
        cal.append(dict(版本=v, 目標=nm, n=int(ok.sum()), 平均預測失敗率=p[ok].mean(), 實際失敗率=g[tgt][ok].mean()))
CAL = pd.DataFrame(cal)
CAL['差'] = CAL.平均預測失敗率 - CAL.實際失敗率
say('\n== 4. 校準：ExDark 預警器的平均預測 vs 實際失敗率 ==')
say(CAL.round(3).to_string(index=False))
CAL.to_csv(os.path.join(TAB, 'F6_校準.csv'), index=False, encoding='utf-8-sig')
with open(os.path.join(TAB, 'F6_結果.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(OUT) + '\n')
