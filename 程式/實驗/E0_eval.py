"""E0：偵測結果的基本數字與抽查圖。

用法：python E0_eval.py <model>
輸出：結果/表/E0_*、obj_<model>.parquet、img_<model>.parquet；結果/圖/E0_抽查.png
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lowlight.common import COCO2EX, FIG, LIGHT_ORDER, ROOT, TAB, load_rgb  # noqa: E402
from lowlight.evaluate import ap_by_class, match_all  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')
plt.rcParams['font.family'] = ['Microsoft JhengHei', 'sans-serif']
model = sys.argv[1] if len(sys.argv) > 1 else 'yolov8s'
I = pd.read_parquet(os.path.join(TAB, 'images.parquet'))
O = pd.read_parquet(os.path.join(TAB, 'objects.parquet'))
D = pd.read_parquet(os.path.join(TAB, f'det_exdark_{model}.parquet'))

# EXIF 有旋轉標記的 8 張：無法確定標註用的方向，剔除
I = I[(I.exif_orient == 1) & (I.n_obj > 0)].copy()  # 另剔除 1 張沒有任何標註的影像
O = O[O.image.isin(set(I.image))]

objs, imgs = match_all(I, O, D)
imgs = imgs.merge(I[['image', 'light', 'inout', 'split', 'w', 'h', 'folder_cls']], on='image')
objs = objs.merge(I[['image', 'light', 'inout', 'split']], on='image')
objs.to_parquet(os.path.join(TAB, f'obj_{model}.parquet'))
imgs.to_parquet(os.path.join(TAB, f'img_{model}.parquet'))

lines = [f'模型 {model}；影像 {len(imgs)}（剔除 EXIF 旋轉 8 張、無標註 1 張）；物體 {len(objs)}',
         f'信心門檻 0.25、IoU 0.5',
         f'物體召回率 {objs.detected.mean():.3f}；影像失敗率（至少漏一個）{imgs.fail.mean():.3f}',
         f'每張平均誤檢 {imgs.n_fp.mean():.2f}；有誤檢的影像 {(imgs.n_fp > 0).mean():.3f}']
ap = ap_by_class(I, O, D)
lines.append(f'mAP50（12 類平均）{np.mean(list(ap.values())):.3f}')
lines.append('各類 AP50：' + '、'.join(f'{k} {v:.2f}' for k, v in sorted(ap.items(), key=lambda x: -x[1])))
for sp in ('train', 'val', 'test'):
    s = imgs[imgs.split == sp]
    lines.append(f'{sp}: {len(s)} 張，失敗率 {s.fail.mean():.3f}')

g = imgs.groupby('light').agg(n=('fail', 'size'), fail=('fail', 'mean'), recall=('recall', 'mean'))
g2 = objs.groupby('light').detected.mean().rename('obj_recall')
g = g.join(g2).reindex(LIGHT_ORDER)
lines.append('\n各光線類型\n' + g.round(3).to_string())
b = pd.qcut(objs.rel_area, 5, labels=['最小', '小', '中', '大', '最大'])
lines.append('\n物體大小五等分的召回率\n' + objs.groupby(b, observed=True).detected.mean().round(3).to_string())
lines.append('\n各類別物體召回率\n' + objs.groupby('cls').detected.mean().sort_values().round(3).to_string())
txt = '\n'.join(lines)
open(os.path.join(TAB, f'E0_摘要_{model}.txt'), 'w', encoding='utf-8').write(txt)
print(txt)

# 抽查圖：測試集隨機 12 張，綠框 = 標註，紅框 = 偵測（信心 ≥ 0.25）
rng = np.random.default_rng(0)
pick = rng.choice(imgs[imgs.split == 'test'].image.to_numpy(), 12, replace=False)
fig, axs = plt.subplots(3, 4, figsize=(16, 10))
P = dict(zip(I.image, I.path))
for ax, im in zip(axs.ravel(), pick):
    a = load_rgb(os.path.join(ROOT, P[im]))
    ax.imshow(np.clip(a.astype(float) * 2.5, 0, 255).astype(np.uint8))  # 只為了看得見，提亮 2.5 倍
    for _, r in O[O.image == im].iterrows():
        ax.add_patch(plt.Rectangle((r.x0, r.y0), r.x1 - r.x0, r.y1 - r.y0, fill=False, ec='lime', lw=1.5))
    dd = D[(D.image == im) & (D['pass'] == 'orig') & (D.conf >= .25)]
    for _, r in dd.iterrows():
        ax.add_patch(plt.Rectangle((r.x0, r.y0), r.x1 - r.x0, r.y1 - r.y0, fill=False, ec='red', lw=1, ls='--'))
        ax.text(r.x0, r.y0, f'{COCO2EX[r.coco_cls]} {r.conf:.2f}', color='red', fontsize=6)
    row = imgs[imgs.image == im].iloc[0]
    ax.set_title(f'{row.light}｜漏 {row.n_miss}／{row.n_gt}', fontsize=9)
    ax.axis('off')
fig.suptitle('抽查（綠：標註；紅虛線：偵測；影像提亮 2.5 倍僅供檢視）')
fig.tight_layout()
fig.savefig(os.path.join(FIG, f'E0_抽查_{model}.png'), dpi=110)
