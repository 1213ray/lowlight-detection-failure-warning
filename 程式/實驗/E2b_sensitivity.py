"""E2 敏感度：預警器是不是只在猜「物體多不多」？

(a) 依標註物體數分層，看各層的 AUROC
(b) 改用「嚴重失敗」= 召回率 < 0.5 當答案，重新訓練與評估
(c) 只用「和物體數無關」的訊號（信心、猶豫比例、一致性）

用法：python E2b_sensitivity.py <model>
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lowlight.common import TAB  # noqa: E402
from lowlight.features import MODEL, QUALITY  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')
model = sys.argv[1] if len(sys.argv) > 1 else 'yolov8s'
img = pd.read_parquet(os.path.join(TAB, f'img_{model}.parquet')).drop(columns=['n_det'])
df = img.merge(pd.read_parquet(os.path.join(TAB, 'quality.parquet')), on='image').merge(
    pd.read_parquet(os.path.join(TAB, f'signals_{model}.parquet')), on='image')
df['severe'] = (df.recall < 0.5).astype(int)
df['ngt_bin'] = pd.cut(df.n_gt, [0, 1, 3, 1000], labels=['1 個', '2–3 個', '4 個以上'])
RATIO = ['max_conf', 'mean_conf', 'mid_ratio', 'small_det_frac', 'flip_agree', 'scale_agree']
SETS = {'影像品質': QUALITY, '模型訊號': MODEL, '合併': QUALITY + MODEL, '比例型訊號（不含框數）': RATIO}
tr, te = df[df.split == 'train'], df[df.split == 'test']


def fit(cols, y):
    c = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                       random_state=0)
    return c.fit(tr[cols], tr[y]).predict_proba(te[cols])[:, 1]


out = [f'模型 {model}；測試集 {len(te)} 張；失敗率 {te.fail.mean():.3f}；嚴重失敗率 {te.severe.mean():.3f}']
rows = []
for name, cols in SETS.items():
    for y in ('fail', 'severe'):
        p = fit(cols, y)
        r = dict(特徵=name, 答案='失敗（漏任一個）' if y == 'fail' else '嚴重（召回 < 0.5）', 全部=roc_auc_score(te[y], p))
        for b in te.ngt_bin.cat.categories:
            m = (te.ngt_bin == b).to_numpy()
            yy = te[y].to_numpy()[m]
            r[f'{b}（{m.sum()} 張）'] = roc_auc_score(yy, p[m]) if 0 < yy.mean() < 1 else np.nan
        rows.append(r)
R = pd.DataFrame(rows)
out.append('\nAUROC：全部與依標註物體數分層\n' + R.round(3).to_string(index=False))
out.append('\n各層失敗率\n' + te.groupby('ngt_bin', observed=True)[['fail', 'severe']].mean().round(3).to_string())
txt = '\n'.join(out)
open(os.path.join(TAB, f'E2b_敏感度_{model}.txt'), 'w', encoding='utf-8').write(txt)
print(txt)
