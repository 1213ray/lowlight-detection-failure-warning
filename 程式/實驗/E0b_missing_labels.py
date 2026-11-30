"""E0 補：抽 200 張檢查 ExDark 漏標，估計漏標比例。

做法（半自動）：
1. 隨機抽 200 張（種子 2026）。
2. 候選漏標：YOLOv8m 原圖推論、信心 ≥ 0.5、和任何標註框 IoU < 0.3 的框（12 類）。
3. 每個候選切成小圖（亮度用 gamma 0.45 拉亮，只為了看清楚），紅框是候選、綠框是標註，拼成縮圖表。
4. 逐一目視判斷，結果填在 結果/表/E0b_漏標判斷.csv（欄位 判斷：漏標／不是／看不清）。
5. 再執行一次：python E0b_missing_labels.py summary 算比例與 Wilson 95% 信賴區間。

限制：只找得到「偵測器看得到、但沒被標」的物體，所以是漏標的下限。
用法（統計環境即可）：python E0b_missing_labels.py [sheets|summary]
"""
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lowlight.common import COCO2EX, FIG, ROOT, TAB, iou_matrix, load_rgb  # noqa: E402

mode = sys.argv[1] if len(sys.argv) > 1 else 'sheets'
I = pd.read_parquet(os.path.join(TAB, 'img_yolov8m.parquet'))
P = pd.read_parquet(os.path.join(TAB, 'images.parquet')).set_index('image')
O = pd.read_parquet(os.path.join(TAB, 'objects.parquet'))
rng = np.random.default_rng(2026)
SAMP = rng.choice(I.image.values, 200, replace=False)
CAND = os.path.join(TAB, 'E0b_候選.csv')
JUDGE = os.path.join(TAB, 'E0b_漏標判斷.csv')


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * p, 100 * (c - h), 100 * (c + h)


if mode == 'sheets':
    D = pd.read_parquet(os.path.join(TAB, 'det_exdark_yolov8m.parquet'))
    D = D[(D['pass'] == 'orig') & (D.conf >= 0.5) & D.image.isin(SAMP)]
    rows = []
    for im in SAMP:
        g = O[O.image == im]
        d = D[D.image == im]
        if len(d) == 0:
            continue
        gt = g[['x0', 'y0', 'x1', 'y1']].to_numpy(float)
        db = d[['x0', 'y0', 'x1', 'y1']].to_numpy(float)
        M = iou_matrix(db, gt)
        best = M.max(1) if len(gt) else np.zeros(len(d))
        for k in np.where(best < 0.3)[0]:
            r = d.iloc[k]
            rows.append(dict(image=im, cls=COCO2EX[int(r.coco_cls)], conf=float(r.conf),
                             x0=r.x0, y0=r.y0, x1=r.x1, y1=r.y1, iou_max=float(best[k])))
    C = pd.DataFrame(rows).reset_index(names='id')
    C.to_csv(CAND, index=False, encoding='utf-8-sig')
    print('候選', len(C), '個，分布在', C.image.nunique(), '張影像')

    T = 240
    font = ImageFont.truetype('msjh.ttc', 15)
    tiles = []
    for r in C.itertuples():
        im = load_rgb(os.path.join(ROOT, P.loc[r.image, 'path']))
        H, W = im.shape[:2]
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        s = max(r.x1 - r.x0, r.y1 - r.y0) * 1.8 + 40
        a0, b0 = int(max(cx - s / 2, 0)), int(max(cy - s / 2, 0))
        a1, b1 = int(min(cx + s / 2, W)), int(min(cy + s / 2, H))
        crop = (255 * (im[b0:b1, a0:a1] / 255.0) ** 0.45).astype(np.uint8)
        t = Image.fromarray(crop)
        sc = T / max(t.size)
        t = t.resize((max(1, int(t.size[0] * sc)), max(1, int(t.size[1] * sc))))
        dr = ImageDraw.Draw(t)
        for g in O[O.image == r.image].itertuples():
            dr.rectangle([(g.x0 - a0) * sc, (g.y0 - b0) * sc, (g.x1 - a0) * sc, (g.y1 - b0) * sc], outline=(0, 255, 0), width=2)
        dr.rectangle([(r.x0 - a0) * sc, (r.y0 - b0) * sc, (r.x1 - a0) * sc, (r.y1 - b0) * sc], outline=(255, 0, 0), width=3)
        tile = Image.new('RGB', (T, T + 20), (30, 30, 30))
        tile.paste(t, (0, 20))
        ImageDraw.Draw(tile).text((3, 1), f'#{r.id} {r.cls} {r.conf:.2f}', fill=(255, 255, 0), font=font)
        tiles.append(tile)
    per = 20
    for s in range(0, len(tiles), per):
        sheet = Image.new('RGB', (5 * T, 4 * (T + 20)), (0, 0, 0))
        for k, tile in enumerate(tiles[s:s + per]):
            sheet.paste(tile, ((k % 5) * T, (k // 5) * (T + 20)))
        sheet.save(os.path.join(FIG, f'E0b_候選_{s // per + 1}.png'))
    print('縮圖表已存到 結果/圖/E0b_候選_*.png')

else:
    C = pd.read_csv(CAND)
    J = pd.read_csv(JUDGE)
    C = C.merge(J[['id', '判斷']], on='id')
    miss = C[C.判斷 == '漏標']
    n_img = len(SAMP)
    k_img = miss.image.nunique()
    n_obj = int(O[O.image.isin(SAMP)].shape[0])
    lines = [f'抽查 {n_img} 張、{n_obj} 個標註物體；候選 {len(C)} 個',
             '判斷：' + ', '.join(f'{k} {v}' for k, v in C.判斷.value_counts().items()),
             '至少有一個漏標的影像：{} 張，{:.1f}%（95% CI {:.1f}–{:.1f}%）'.format(k_img, *wilson(k_img, n_img)),
             '漏標物體數／（標註＋漏標）：{} / {} = {:.1f}%（95% CI {:.1f}–{:.1f}%）'.format(
                 len(miss), n_obj + len(miss), *wilson(len(miss), n_obj + len(miss))),
             '漏標的類別：' + ', '.join(f'{k} {v}' for k, v in miss.cls.value_counts().items()),
             '說明：只找得到偵測器看得到（信心 ≥ 0.5）的漏標，是下限。']
    txt = '\n'.join(lines)
    print(txt)
    with open(os.path.join(TAB, 'E0b_漏標摘要.txt'), 'w', encoding='utf-8') as f:
        f.write(txt + '\n')
