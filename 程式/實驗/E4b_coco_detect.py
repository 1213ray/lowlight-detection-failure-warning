"""E4b 準備：COCO val2017 中含 12 類的影像，原圖（正常光）與模擬變暗各偵測一次（三種推論），並算影像品質。

用法：python E4b_coco_detect.py <model>
輸出：結果/表/coco_images.parquet、coco_objects.parquet、det_coco_<model>.parquet、coco_quality.parquet
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lowlight.common import EX2COCO, KEEP_IDS, ROOT, TAB, WEIGHTS, load_rgb  # noqa: E402
from lowlight.darken import darken  # noqa: E402
from lowlight.features import quality_arr  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')
model_name = sys.argv[1] if len(sys.argv) > 1 else 'yolov8s'
RAW = os.path.join(ROOT, '資料', 'COCO_raw')
# COCO json 的類別編號 → ExDark 名稱
JSON2EX = {1: 'People', 2: 'Bicycle', 3: 'Car', 4: 'Motorbike', 6: 'Bus', 9: 'Boat', 17: 'Cat', 18: 'Dog',
           44: 'Bottle', 47: 'Cup', 62: 'Chair', 67: 'Table'}
MIN_REL_AREA = 0.002  # 太小的物體不當標準答案（ExDark 的物體多半較大）

ip, op = os.path.join(TAB, 'coco_images.parquet'), os.path.join(TAB, 'coco_objects.parquet')
if not os.path.exists(ip):
    J = json.load(open(os.path.join(RAW, 'annotations', 'instances_val2017.json'), encoding='utf-8'))
    info = {im['id']: im for im in J['images']}
    objs = []
    for a in J['annotations']:
        if a['category_id'] not in JSON2EX or a.get('iscrowd', 0):
            continue
        im = info[a['image_id']]
        x, y, w, h = a['bbox']
        rel = w * h / (im['width'] * im['height'])
        if rel < MIN_REL_AREA:
            continue
        objs.append(dict(image=str(a['image_id']), obj=a['id'], cls=JSON2EX[a['category_id']], x0=x, y0=y,
                         x1=x + w, y1=y + h, area=w * h, rel_area=rel))
    O = pd.DataFrame(objs)
    keep = sorted(set(O.image), key=int)
    I = pd.DataFrame([dict(image=k, path=os.path.relpath(os.path.join(RAW, 'val2017', info[int(k)]['file_name']), ROOT),
                           w=info[int(k)]['width'], h=info[int(k)]['height']) for k in keep])
    I.to_parquet(ip)
    O.to_parquet(op)
I = pd.read_parquet(ip)
print('COCO 影像', len(I))

os.chdir(WEIGHTS)
from ultralytics import YOLO  # noqa: E402

model = YOLO(model_name + '.pt')
PASSES = [('orig', 640, False), ('flip', 640, True), ('s512', 512, False)]
rows, qrows = [], []
t0 = time.time()
B = 32
need_q = not os.path.exists(os.path.join(TAB, 'coco_quality.parquet'))
for s in range(0, len(I), B):
    chunk = I.iloc[s:s + B]
    base = [load_rgb(os.path.join(ROOT, p)) for p in chunk.path]
    for variant in ('normal', 'dark'):
        ims, keys = [], []
        for im_id, a in zip(chunk.image, base):
            if variant == 'dark':
                a, prm = darken(a, int(im_id))
            else:
                prm = dict(k=1.0, photons=np.inf, read=0.0)
            ims.append(a)
            keys.append(f'{im_id}_{variant}')
            if need_q:
                qrows.append(dict(image=keys[-1], **prm, **quality_arr(a)))
        for pname, sz, flip in PASSES:
            batch = [np.ascontiguousarray((a[:, ::-1] if flip else a)[:, :, ::-1]) for a in ims]
            res = model.predict(batch, imgsz=sz, conf=0.001, iou=0.7, max_det=300, classes=KEEP_IDS, verbose=False)
            for k, r in enumerate(res):
                b = r.boxes
                xyxy = b.xyxy.cpu().numpy().astype(float)
                if flip and len(xyxy):
                    W = ims[k].shape[1]
                    xyxy[:, [0, 2]] = W - xyxy[:, [2, 0]]
                for (x0, y0, x1, y1), c, cl in zip(xyxy, b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)):
                    rows.append((keys[k], pname, int(cl), float(c), x0, y0, x1, y1))
    if s % 640 == 0:
        print(f'{s}/{len(I)} {time.time() - t0:.0f}s', flush=True)
D = pd.DataFrame(rows, columns=['image', 'pass', 'coco_cls', 'conf', 'x0', 'y0', 'x1', 'y1'])
D.to_parquet(os.path.join(TAB, f'det_coco_{model_name}.parquet'))
if need_q:
    pd.DataFrame(qrows).to_parquet(os.path.join(TAB, 'coco_quality.parquet'))
print('完成', len(D), f'{time.time() - t0:.0f}s')
