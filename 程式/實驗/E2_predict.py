"""E2：預警器。只用影像品質、只用模型訊號、兩者合併；另有一個上線時拿不到的參考（光線類型標籤）。

用法：python E2_predict.py <model>
分組：原作者的 train 建模、val 校準（E3 用）、test 評估。
輸出：結果/表/E2_*、pred_<model>.parquet；結果/圖/E2_*
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lowlight.common import FIG, TAB  # noqa: E402
from lowlight.features import MODEL, QUALITY  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')
plt.rcParams['font.family'] = ['Microsoft JhengHei', 'sans-serif']
model = sys.argv[1] if len(sys.argv) > 1 else 'yolov8s'
img = pd.read_parquet(os.path.join(TAB, f'img_{model}.parquet'))
Q = pd.read_parquet(os.path.join(TAB, 'quality.parquet'))
M = pd.read_parquet(os.path.join(TAB, f'signals_{model}.parquet'))
df = img.drop(columns=['n_det']).merge(Q, on='image').merge(M, on='image')  # img 的 n_det 和訊號表重名

# 偏態大的特徵取 log
LOG = ['noise_sigma', 'blur_lapvar', 'grad_mean', 'n_det', 'n_mid', 'flip_ndiff', 'scale_ndiff', 'sat_frac', 'dark_frac']
for c in LOG:
    df[c] = np.log(df[c] + (1e-4 if c in ('noise_sigma', 'blur_lapvar', 'grad_mean', 'sat_frac', 'dark_frac') else 1))
light_dummies = pd.get_dummies(df[['light', 'inout']]).astype(float)
LIGHTF = list(light_dummies.columns)
df = pd.concat([df, light_dummies], axis=1)
SETS = {'影像品質': QUALITY, '模型訊號': MODEL, '合併': QUALITY + MODEL, '參考：光線標籤': LIGHTF}

tr, va, te = (df[df.split == s] for s in ('train', 'val', 'test'))
y_tr, y_va, y_te = tr.fail.to_numpy(), va.fail.to_numpy(), te.fail.to_numpy()


def ece(y, p, k=10):
    b = np.minimum((p * k).astype(int), k - 1)
    return sum(abs(y[b == i].mean() - p[b == i].mean()) * (b == i).mean() for i in range(k) if (b == i).any())


preds = {'image': np.concatenate([va.image, te.image]), 'split': ['val'] * len(va) + ['test'] * len(te),
         'fail': np.concatenate([y_va, y_te])}
rows = []
for name, cols in SETS.items():
    for algo in ('邏輯斯', '梯度提升'):
        if algo == '邏輯斯':
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        else:
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                 l2_regularization=1.0, random_state=0)
        clf.fit(tr[cols], y_tr)
        pv, pt = clf.predict_proba(va[cols])[:, 1], clf.predict_proba(te[cols])[:, 1]
        preds[f'{name}|{algo}'] = np.concatenate([pv, pt])
        rows.append(dict(特徵=name, 方法=algo, AUROC=roc_auc_score(y_te, pt), AUPRC=average_precision_score(y_te, pt),
                         Brier=brier_score_loss(y_te, pt), ECE=ece(y_te, pt)))
        if name == '合併' and algo == '梯度提升':
            pim = permutation_importance(clf, te[cols], y_te, scoring='roc_auc', n_repeats=10, random_state=0)
            imp = pd.Series(pim.importances_mean, index=cols).sort_values(ascending=False)
        if name == '合併' and algo == '邏輯斯':
            coef = pd.Series(clf[-1].coef_[0], index=cols).sort_values(key=abs, ascending=False)
R = pd.DataFrame(rows)
P = pd.DataFrame(preds)
P.to_parquet(os.path.join(TAB, f'pred_{model}.parquet'))

# 成對 bootstrap：同一組測試影像，AUROC 差的 95% 信賴區間
rng = np.random.default_rng(0)
B = 2000
idx = rng.integers(0, len(y_te), (B, len(y_te)))
Pt = P[P.split == 'test']
pairs = [('合併|梯度提升', '影像品質|梯度提升'), ('合併|梯度提升', '模型訊號|梯度提升'), ('模型訊號|梯度提升', '影像品質|梯度提升'),
         ('合併|梯度提升', '合併|邏輯斯'), ('合併|梯度提升', '參考：光線標籤|梯度提升')]
brows = []
for a, b in pairs:
    pa, pb = Pt[a].to_numpy(), Pt[b].to_numpy()
    d = []
    for ii in idx:
        yy = y_te[ii]
        if yy.min() == yy.max():
            continue
        d.append(roc_auc_score(yy, pa[ii]) - roc_auc_score(yy, pb[ii]))
    d = np.array(d)
    brows.append(dict(比較=f'{a} − {b}', 差=roc_auc_score(y_te, pa) - roc_auc_score(y_te, pb),
                      lo=np.quantile(d, .025), hi=np.quantile(d, .975), 單尾p=(d <= 0).mean()))
BT = pd.DataFrame(brows)

out = [f'模型 {model}；train {len(tr)}、val {len(va)}、test {len(te)}；test 失敗率 {y_te.mean():.3f}',
       '\n測試集表現\n' + R.round(4).to_string(index=False),
       '\n成對 bootstrap（2,000 次）\n' + BT.round(4).to_string(index=False),
       '\n合併＋梯度提升：置換重要度（AUROC 下降）\n' + imp.round(4).to_string(),
       '\n合併＋邏輯斯：標準化係數（正 = 越大越容易失敗）\n' + coef.round(3).to_string()]
# 只看影像品質時，各光線類型的平均預測 vs 實際
te2 = te.assign(p=Pt['合併|梯度提升'].to_numpy(), pq=Pt['影像品質|梯度提升'].to_numpy())
out.append('\n各光線類型：實際失敗率 vs 平均預測（測試集）\n' +
           te2.groupby('light').agg(n=('fail', 'size'), 實際=('fail', 'mean'), 合併預測=('p', 'mean'), 品質預測=('pq', 'mean')).round(3).to_string())
txt = '\n'.join(out)
open(os.path.join(TAB, f'E2_結果_{model}.txt'), 'w', encoding='utf-8').write(txt)
print(txt)

# 圖：ROC 與校準
from sklearn.metrics import roc_curve  # noqa: E402
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for k, c in zip(['影像品質|梯度提升', '模型訊號|梯度提升', '合併|梯度提升', '參考：光線標籤|梯度提升'], ['C0', 'C1', 'C3', 'gray']):
    f, t, _ = roc_curve(y_te, Pt[k])
    ax[0].plot(f, t, color=c, ls='--' if '參考' in k else '-', label=f'{k.split("|")[0]}（{roc_auc_score(y_te, Pt[k]):.3f}）')
    p = Pt[k].to_numpy()
    bins = np.quantile(p, np.linspace(0, 1, 11))
    cb = np.clip(np.searchsorted(bins, p, side='right') - 1, 0, 9)
    ax[1].plot([p[cb == i].mean() for i in range(10)], [y_te[cb == i].mean() for i in range(10)], 'o-', color=c, ms=4)
ax[0].plot([0, 1], [0, 1], ':', color='k')
ax[0].set_xlabel('誤報率（成功被說成會失敗）')
ax[0].set_ylabel('抓到的失敗比例')
ax[0].set_title('ROC（測試集，括號為 AUROC）')
ax[0].legend(fontsize=8)
ax[1].plot([0, 1], [0, 1], ':', color='k')
ax[1].set_xlabel('預測失敗機率')
ax[1].set_ylabel('實際失敗比例')
ax[1].set_title('校準（10 等分）')
fig.tight_layout()
fig.savefig(os.path.join(FIG, f'E2_預警器_{model}.png'), dpi=120)
