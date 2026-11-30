"""敏感度：ExDark 的 Car 可能包含卡車，YOLO 會判成 truck，原本算漏檢。
把 truck（COCO 7）也算成 Car，看 Car 召回率與影像失敗率變多少。只重跑原圖推論。

用法：python E0c_truck_check.py <model>
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lowlight.common import KEEP_IDS, ROOT, TAB, WEIGHTS, load_rgb  # noqa: E402
from lowlight.evaluate import match_all  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')
model_name = sys.argv[1] if len(sys.argv) > 1 else 'yolov8s'
I = pd.read_parquet(os.path.join(TAB, 'images.parquet'))
I = I[(I.exif_orient == 1) & (I.n_obj > 0)]
O = pd.read_parquet(os.path.join(TAB, 'objects.parquet'))
O = O[O.image.isin(set(I.image))]
os.chdir(WEIGHTS)
from ultralytics import YOLO  # noqa: E402

model = YOLO(model_name + '.pt')
rows = []
paths = [os.path.join(ROOT, p) for p in I.path]
for s in range(0, len(paths), 32):
    ims = [np.ascontiguousarray(load_rgb(p)[:, :, ::-1]) for p in paths[s:s + 32]]
    for k, r in enumerate(model.predict(ims, imgsz=640, conf=0.25, iou=0.7, classes=KEEP_IDS + [7], verbose=False)):
        for (x0, y0, x1, y1), c, cl in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            rows.append((I.image.iat[s + k], 'orig', 2 if int(cl) == 7 else int(cl), float(c), x0, y0, x1, y1))
D = pd.DataFrame(rows, columns=['image', 'pass', 'coco_cls', 'conf', 'x0', 'y0', 'x1', 'y1'])
o2, i2 = match_all(I, O, D)
o1 = pd.read_parquet(os.path.join(TAB, f'obj_{model_name}.parquet'))
i1 = pd.read_parquet(os.path.join(TAB, f'img_{model_name}.parquet'))
txt = (f'模型 {model_name}\nCar 召回率：原本 {o1[o1.cls == "Car"].detected.mean():.3f} → truck 也算 Car {o2[o2.cls == "Car"].detected.mean():.3f}\n'
       f'全部物體召回率：{o1.detected.mean():.3f} → {o2.detected.mean():.3f}\n影像失敗率：{i1.fail.mean():.3f} → {i2.fail.mean():.3f}')
open(os.path.join(TAB, f'E0c_卡車_{model_name}.txt'), 'w', encoding='utf-8').write(txt)
print(txt)
