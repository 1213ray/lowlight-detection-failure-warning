"""整理 ExDark：影像表、物體表、資料檢查。

輸出 結果/表/images.parquet、objects.parquet、prep_檢查.txt
"""
import collections
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
RAW = os.path.join(ROOT, '資料', 'ExDark_raw')
OUT = os.path.join(ROOT, '結果', '表')
os.makedirs(OUT, exist_ok=True)

CLASSES = ['Bicycle', 'Boat', 'Bottle', 'Bus', 'Car', 'Cat', 'Chair', 'Cup', 'Dog', 'Motorbike', 'People', 'Table']
LIGHT = ['Low', 'Ambient', 'Object', 'Single', 'Weak', 'Strong', 'Screen', 'Window', 'Shadow', 'Twilight']
SPLIT = ['train', 'val', 'test']

meta = {}
for line in open(os.path.join(RAW, 'imageclasslist.txt'), encoding='utf-8'):
    p = line.split()
    if len(p) == 5 and p[1].isdigit():
        meta[p[0]] = dict(folder_cls=CLASSES[int(p[1]) - 1], light=LIGHT[int(p[2]) - 1],
                          inout='indoor' if p[3] == '1' else 'outdoor', split=SPLIT[int(p[4]) - 1])

imgs, objs, notes = [], [], collections.Counter()
for c in CLASSES:
    for f in sorted(os.listdir(os.path.join(RAW, 'ExDark', c))):
        path = os.path.join(RAW, 'ExDark', c, f)
        with Image.open(path) as im:
            w, h = im.size
            mode = im.mode
            try:
                ori = im.getexif().get(274, 1)
            except Exception:
                ori = 1
        m = meta.get(f)
        if m is None:
            notes['不在 imageclasslist'] += 1
            continue
        if m['folder_cls'] != c:
            notes['資料夾和清單類別不同'] += 1
        ann = os.path.join(RAW, 'ExDark_Annno', c, f + '.txt')
        rows = [l.split() for l in open(ann, encoding='utf-8', errors='ignore').read().splitlines()[1:] if l.strip()]
        for k, r in enumerate(rows):
            x, y, bw, bh = map(float, r[1:5])
            x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + bw, w), min(y + bh, h)
            out = (x < -1) or (y < -1) or (x + bw > w + 1) or (y + bh > h + 1)
            notes['框超出影像'] += out
            if x1 - x0 < 1 or y1 - y0 < 1:
                notes['框面積為 0（剔除）'] += 1
                continue
            objs.append(dict(image=f, obj=k, cls=r[0], x0=x0, y0=y0, x1=x1, y1=y1,
                             area=(x1 - x0) * (y1 - y0), rel_area=(x1 - x0) * (y1 - y0) / (w * h), clipped=out))
        imgs.append(dict(image=f, path=os.path.relpath(path, ROOT), w=w, h=h, mode=mode, exif_orient=ori,
                         n_obj=len(rows), **m))
        notes[f'mode={mode}'] += 1
        if ori != 1:
            notes['EXIF 旋轉不是 1'] += 1

I = pd.DataFrame(imgs)
O = pd.DataFrame(objs)
I.to_parquet(os.path.join(OUT, 'images.parquet'))
O.to_parquet(os.path.join(OUT, 'objects.parquet'))

lines = [f'影像 {len(I)}，物體 {len(O)}', f'每張物體數 平均 {I.n_obj.mean():.2f}、中位數 {I.n_obj.median():.0f}、最大 {I.n_obj.max()}']
lines += [f'{k}: {v}' for k, v in sorted(notes.items())]
lines.append('物體相對面積分位數 ' + ' '.join(f'{q:.0%}:{O.rel_area.quantile(q):.4f}' for q in (.1, .25, .5, .75, .9)))
lines.append('影像寬度分位數 ' + ' '.join(f'{q:.0%}:{I.w.quantile(q):.0f}' for q in (.1, .5, .9)))
lines.append('\n光線 × 分組\n' + pd.crosstab(I.light, I.split, margins=True).to_string())
lines.append('\n光線 × 室內外\n' + pd.crosstab(I.light, I.inout, margins=True).to_string())
lines.append('\n物體類別\n' + O.cls.value_counts().to_string())
txt = '\n'.join(lines)
open(os.path.join(OUT, 'prep_檢查.txt'), 'w', encoding='utf-8').write(txt)
print(txt)
