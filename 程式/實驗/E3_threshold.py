"""E3：預警門檻。

主要預警器：模型訊號＋邏輯斯（E2 中最簡單、表現和最好的一樣）。
1. 人工複查比例 vs 抓到的失敗比例；放行比例 vs 放行影像中的失敗率（風險–覆蓋）
2. 共形門檻（只用失敗影像校準）：保證新的失敗影像被放行的機率 ≤ α
3. 把 val＋test 隨機對半 1,000 次，檢查保證是否成立
4. 各光線類型：整體有保證，個別類型不一定

用法：python E3_threshold.py <model>
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lowlight.common import FIG, LIGHT_ORDER, TAB  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')
plt.rcParams['font.family'] = ['Microsoft JhengHei', 'sans-serif']
model = sys.argv[1] if len(sys.argv) > 1 else 'yolov8s'
KEY = '模型訊號|邏輯斯'
P = pd.read_parquet(os.path.join(TAB, f'pred_{model}.parquet'))
img = pd.read_parquet(os.path.join(TAB, f'img_{model}.parquet'))[['image', 'light', 'n_gt']]
P = P.merge(img, on='image')
va, te = P[P.split == 'val'], P[P.split == 'test']
ALPHAS = [0.05, 0.10, 0.20]


def conformal_tau(p_cal, y_cal, a):
    """放行條件 p < τ。τ 取校準集失敗影像分數的第 k 小，k = ⌊a(n1+1)⌋。"""
    s = np.sort(p_cal[y_cal == 1])
    k = int(np.floor(a * (len(s) + 1)))
    return -np.inf if k < 1 else s[k - 1]


def evaluate(p, y, tau):
    acc = p < tau
    return dict(漏放率=(acc & (y == 1)).sum() / max((y == 1).sum(), 1), 複查比例=(~acc).mean(),
                放行中失敗率=y[acc].mean() if acc.any() else np.nan, 放行比例=acc.mean())


out = [f'模型 {model}；預警器 {KEY}；校準 val {len(va)} 張（失敗 {int(va.fail.sum())}）；測試 test {len(te)} 張；test 失敗率 {te.fail.mean():.3f}',
       '漏放率 = 失敗影像中沒被送去複查的比例；共形保證：期望漏放率 ≤ α']
rows = []
pv, yv, pt, yt = va[KEY].to_numpy(), va.fail.to_numpy(), te[KEY].to_numpy(), te.fail.to_numpy()
for a in ALPHAS:
    tau = conformal_tau(pv, yv, a)
    r = evaluate(pt, yt, tau)
    rows.append(dict(α=a, 門檻=tau, **r, 隨機抽查要看的比例=1 - a))
T = pd.DataFrame(rows)
out.append('\n1. 共形門檻在測試集的表現\n' + T.round(3).to_string(index=False))
out.append('（「隨機抽查要看的比例」：不用預警器、隨機挑影像複查，要抓到 1−α 的失敗就得看 1−α 的影像）')

# 隨機切分 1,000 次
pool = pd.concat([va, te])
pp, yy = pool[KEY].to_numpy(), pool.fail.to_numpy()
rng = np.random.default_rng(1)
rep = {a: [] for a in ALPHAS}
for _ in range(1000):
    perm = rng.permutation(len(pool))
    c, t = perm[:len(pool) // 2], perm[len(pool) // 2:]
    for a in ALPHAS:
        rep[a].append(evaluate(pp[t], yy[t], conformal_tau(pp[c], yy[c], a)))
rr = []
for a in ALPHAS:
    d = pd.DataFrame(rep[a])
    rr.append(dict(α=a, 平均漏放率=d.漏放率.mean(), 漏放率95分位=d.漏放率.quantile(.95),
                   超過α的次數比例=(d.漏放率 > a).mean(), 平均複查比例=d.複查比例.mean(), 平均放行中失敗率=d.放行中失敗率.mean()))
out.append('\n2. val＋test 隨機對半 1,000 次\n' + pd.DataFrame(rr).round(3).to_string(index=False))
out.append('（保證的是「平均」漏放率 ≤ α；單次切分可能超過，超過的比例約一半屬正常）')

# 各光線類型（α = 0.10）
tau10 = conformal_tau(pv, yv, 0.10)
g = []
for l in LIGHT_ORDER:
    m = (te.light == l).to_numpy()
    e = evaluate(pt[m], yt[m], tau10)
    g.append(dict(光線=l, 張數=int(m.sum()), 失敗數=int(yt[m].sum()), **e))
out.append('\n3. α = 0.10 的門檻，在各光線類型的測試結果\n' + pd.DataFrame(g).round(3).to_string(index=False))

# 依物體數
g2 = []
for name, m in (('1 個', te.n_gt == 1), ('2–3 個', te.n_gt.between(2, 3)), ('4 個以上', te.n_gt >= 4)):
    m = m.to_numpy()
    g2.append(dict(物體數=name, 張數=int(m.sum()), **evaluate(pt[m], yt[m], tau10)))
out.append('\n4. α = 0.10，依標註物體數\n' + pd.DataFrame(g2).round(3).to_string(index=False))
txt = '\n'.join(out)
open(os.path.join(TAB, f'E3_結果_{model}.txt'), 'w', encoding='utf-8').write(txt)
print(txt)

# 圖
order = np.argsort(-pt)
review = np.arange(1, len(pt) + 1) / len(pt)
caught = np.cumsum(yt[order]) / yt.sum()
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
ax[0].plot(review, caught, color='C3', label='用預警器挑')
ax[0].plot([0, 1], [0, 1], ':', color='k', label='隨機挑')
for a, c in zip(ALPHAS, ['C2', 'C1', 'C0']):
    r = T[T.α == a].iloc[0]
    ax[0].plot(r.複查比例, 1 - r.漏放率, 'o', color=c, ms=8, label=f'共形門檻 α={a}：看 {r.複查比例:.0%}、抓到 {1 - r.漏放率:.0%}')
ax[0].set_xlabel('送人工複查的影像比例')
ax[0].set_ylabel('抓到的失敗比例')
ax[0].set_title('要看多少張，能抓到多少失敗（測試集）')
ax[0].legend(fontsize=8, loc='lower right')
acc_order = np.argsort(pt)
cov = np.arange(1, len(pt) + 1) / len(pt)
risk = np.cumsum(yt[acc_order]) / np.arange(1, len(pt) + 1)
ax[1].plot(cov, risk, color='C3', label='用預警器放行')
ax[1].axhline(yt.mean(), ls=':', color='k', label=f'全部放行（{yt.mean():.0%}）')
ax[1].set_xlabel('直接放行的比例')
ax[1].set_ylabel('放行影像中的失敗率')
ax[1].set_title('放行越少，放行的越可靠')
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, f'E3_門檻_{model}.png'), dpi=120)

# 5. 嚴重失敗（召回率 < 0.5）：同樣的流程，預警器改用嚴重失敗重新訓練
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from lowlight.features import MODEL  # noqa: E402

full = pd.read_parquet(os.path.join(TAB, f'img_{model}.parquet')).drop(columns=['n_det']).merge(
    pd.read_parquet(os.path.join(TAB, f'signals_{model}.parquet')), on='image')
for c in ['n_det', 'n_mid', 'flip_ndiff', 'scale_ndiff']:
    full[c] = np.log(full[c] + 1)
full['severe'] = (full.recall < 0.5).astype(int)
f_tr, f_va, f_te = (full[full.split == s] for s in ('train', 'val', 'test'))
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(f_tr[MODEL], f_tr.severe)
sv, st = clf.predict_proba(f_va[MODEL])[:, 1], clf.predict_proba(f_te[MODEL])[:, 1]
yv5, yt5 = f_va.severe.to_numpy(), f_te.severe.to_numpy()
from sklearn.metrics import roc_auc_score  # noqa: E402
rows5 = [dict(α=a, **evaluate(st, yt5, conformal_tau(sv, yv5, a))) for a in ALPHAS]
txt5 = (f'\n5. 嚴重失敗（召回率 < 0.5）：test 嚴重失敗率 {yt5.mean():.3f}，預警器 AUROC {roc_auc_score(yt5, st):.3f}\n'
        + pd.DataFrame(rows5).round(3).to_string(index=False))
print(txt5)
open(os.path.join(TAB, f'E3_結果_{model}.txt'), 'a', encoding='utf-8').write('\n' + txt5)
