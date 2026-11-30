"""E1：偵測失敗和光線類型、室內外、物體大小的關係。

用法：python E1_factors.py <model>
輸出：結果/表/E1_*、結果/圖/E1_*
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402
from statsmodels.stats.proportion import proportion_confint  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lowlight.common import FIG, LIGHT_ORDER, TAB  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')
plt.rcParams['font.family'] = ['Microsoft JhengHei', 'sans-serif']
model = sys.argv[1] if len(sys.argv) > 1 else 'yolov8s'
img = pd.read_parquet(os.path.join(TAB, f'img_{model}.parquet'))
obj = pd.read_parquet(os.path.join(TAB, f'obj_{model}.parquet'))
img['log_ngt'] = np.log(img.n_gt)
obj['log_area'] = np.log10(obj.rel_area)
obj['det'] = obj.detected.astype(int)
out = [f'模型 {model}；影像 {len(img)}、物體 {len(obj)}；失敗 = 至少漏掉一個物體（信心 0.25、IoU 0.5）']

# 1. 各光線類型的失敗率與 95% Wilson 信賴區間
g = img.groupby('light').fail.agg(['sum', 'size']).reindex(LIGHT_ORDER)
lo, hi = proportion_confint(g['sum'], g['size'], method='wilson')
g['rate'], g['lo'], g['hi'] = g['sum'] / g['size'], lo, hi
og = obj.groupby('light').det.agg(['mean', 'size']).reindex(LIGHT_ORDER)
g['obj_recall'] = og['mean']
g['mean_ngt'] = img.groupby('light').n_gt.mean().reindex(LIGHT_ORDER)
out.append('\n1. 各光線類型\n' + g.round(3).to_string())

# 2. 物體層級：GEE 邏輯斯迴歸（同一張影像的物體不獨立，可交換相關）
m_obj = smf.gee('det ~ C(light, Treatment("Ambient")) + C(inout) + log_area + C(cls)', groups='image', data=obj,
                family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
ci = m_obj.conf_int()
tab = pd.DataFrame({'OR': np.exp(m_obj.params), 'lo': np.exp(ci[0]), 'hi': np.exp(ci[1]), 'p': m_obj.pvalues})
tab = tab[[('light' in i) or ('inout' in i) or ('log_area' in i) for i in tab.index]]
tab.index = [i.replace('C(light, Treatment("Ambient"))', '光線').replace('C(inout)', '') for i in tab.index]
tab['p_holm'] = np.nan
lm = [i for i in tab.index if i.startswith('光線')]
tab.loc[lm, 'p_holm'] = multipletests(tab.loc[lm, 'p'], method='holm')[1]
out.append('\n2. 物體被偵測到的勝算比（GEE，以 Ambient、室內為基準；log_area = 相對面積取 log10，每 +1 代表面積 ×10）\n'
           f'   影像內相關 {m_obj.cov_struct.dep_params:.3f}\n' + tab.round(4).to_string())

# 3. 影像層級：邏輯斯迴歸，失敗 ~ 光線 + 室內外 + log(物體數)
m_img = smf.logit('fail ~ C(light, Treatment("Ambient")) + C(inout) + log_ngt', data=img).fit(disp=0)
ci = m_img.conf_int()
t3 = pd.DataFrame({'OR': np.exp(m_img.params), 'lo': np.exp(ci[0]), 'hi': np.exp(ci[1]), 'p': m_img.pvalues})
t3.index = [i.replace('C(light, Treatment("Ambient"))', '光線').replace('C(inout)', '') for i in t3.index]
out.append('\n3. 影像失敗的勝算比（邏輯斯迴歸；log_ngt = 標註物體數取自然對數）\n' + t3.drop('Intercept').round(4).to_string())

# 4. 交互作用：只用室內外都有的 6 種光線
six = ['Low', 'Ambient', 'Object', 'Single', 'Weak', 'Strong']
s6 = img[img.light.isin(six)]
f0 = smf.logit('fail ~ C(light) + C(inout) + log_ngt', data=s6).fit(disp=0)
f1 = smf.logit('fail ~ C(light) * C(inout) + log_ngt', data=s6).fit(disp=0)
lr = 2 * (f1.llf - f0.llf)
dfd = f1.df_model - f0.df_model
out.append(f'\n4. 光線 × 室內外交互作用（6 種光線、{len(s6)} 張）：概似比 {lr:.2f}，自由度 {dfd:.0f}，p = {stats.chi2.sf(lr, dfd):.4f}')
ct = s6.groupby(['light', 'inout']).fail.agg(['mean', 'size']).unstack()
out.append(ct.round(3).to_string())
# 二因子 ANOVA（每張影像的召回率；召回率有上下界，只當輔助）
a2 = sm.stats.anova_lm(smf.ols('recall ~ C(light) * C(inout)', data=s6).fit(), typ=2)
a2['偏eta2'] = a2.sum_sq / (a2.sum_sq + a2.loc['Residual', 'sum_sq'])
a2.loc['Residual', '偏eta2'] = np.nan
out.append('二因子 ANOVA（召回率）\n' + a2.round(4).to_string())

# 5. 室內 vs 室外
r = img.groupby('inout').fail.agg(['sum', 'size'])
p1, p2 = r.loc['indoor', 'sum'] / r.loc['indoor', 'size'], r.loc['outdoor', 'sum'] / r.loc['outdoor', 'size']
se = np.sqrt(p1 * (1 - p1) / r.loc['indoor', 'size'] + p2 * (1 - p2) / r.loc['outdoor', 'size'])
out.append(f'\n5. 室內失敗率 {p1:.3f}（{r.loc["indoor", "size"]} 張） vs 室外 {p2:.3f}（{r.loc["outdoor", "size"]} 張）：'
           f'差 {p2 - p1:+.3f}，95% CI {p2 - p1 - 1.96 * se:+.3f} 到 {p2 - p1 + 1.96 * se:+.3f}；'
           f'平均物體數 室內 {img[img.inout == "indoor"].n_gt.mean():.2f}、室外 {img[img.inout == "outdoor"].n_gt.mean():.2f}')
txt = '\n'.join(out)
open(os.path.join(TAB, f'E1_結果_{model}.txt'), 'w', encoding='utf-8').write(txt)
print(txt)

# 圖：左 失敗率（依光線），右 物體大小的召回率
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
x = np.arange(len(g))
ax[0].errorbar(x, g.rate, yerr=[g.rate - g.lo, g.hi - g.rate], fmt='o', capsize=4, color='C3', label='影像失敗率')
ax[0].plot(x, 1 - g.obj_recall, 's', color='C0', label='物體漏檢率')
ax[0].set_xticks(x, [f'{l}\n(n={n})' for l, n in zip(g.index, g['size'])], fontsize=8)
ax[0].set_ylabel('比例')
ax[0].set_title('各光線類型（95% 信賴區間）')
ax[0].legend()
bins = np.quantile(obj.log_area, np.linspace(0, 1, 11))
c = pd.cut(obj.log_area, bins, include_lowest=True)
s = obj.groupby(c, observed=True).det.agg(['mean', 'size'])
mid = [(i.left + i.right) / 2 for i in s.index]
lo, hi = proportion_confint(s['mean'] * s['size'], s['size'], method='wilson')
ax[1].errorbar(mid, s['mean'], yerr=[s['mean'] - lo, hi - s['mean']], fmt='o-', capsize=3)
ax[1].set_xlabel('物體相對面積（log10）')
ax[1].set_ylabel('召回率')
ax[1].set_title('物體越小越容易漏掉')
fig.tight_layout()
fig.savefig(os.path.join(FIG, f'E1_光線與大小_{model}.png'), dpi=120)
