"""用 COCO 預訓練 YOLOv8 偵測 ExDark（或 COCO 對照），存所有框。

三種推論：原圖 640、水平翻轉 640、縮小 512。翻轉的框會轉回原座標。
用法：python E0_detect.py <model: yolov8s|yolov8m> <set: exdark|coco>
輸出：結果/表/det_<set>_<model>.parquet
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lowlight.common import KEEP_IDS, ROOT, TAB, WEIGHTS, load_rgb  # noqa: E402

model_name = sys.argv[1] if len(sys.argv) > 1 else 'yolov8s'
which = sys.argv[2] if len(sys.argv) > 2 else 'exdark'
os.chdir(WEIGHTS)  # ultralytics 會把權重下載到目前資料夾
from ultralytics import YOLO  # noqa: E402

model = YOLO(model_name + '.pt')
if which == 'exdark':
    I = pd.read_parquet(os.path.join(TAB, 'images.parquet'))
else:
    I = pd.read_parquet(os.path.join(TAB, 'coco_images.parquet'))
paths = [os.path.join(ROOT, p) for p in I.path]
PASSES = [('orig', 640, False), ('flip', 640, True), ('s512', 512, False)]

rows = []
t0 = time.time()
B = 32
for s in range(0, len(paths), B):
    ims = [load_rgb(p) for p in paths[s:s + B]]
    for pname, sz, flip in PASSES:
        batch = [np.ascontiguousarray((im[:, ::-1] if flip else im)[:, :, ::-1]) for im in ims]  # RGB → BGR
        res = model.predict(batch, imgsz=sz, conf=0.001, iou=0.7, max_det=300, classes=KEEP_IDS,
                            verbose=False, half=True)
        for k, r in enumerate(res):
            b = r.boxes
            xyxy = b.xyxy.cpu().numpy().astype(float)
            if flip and len(xyxy):
                W = ims[k].shape[1]
                xyxy[:, [0, 2]] = W - xyxy[:, [2, 0]]
            for (x0, y0, x1, y1), c, cl in zip(xyxy, b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)):
                rows.append((I.image.iat[s + k], pname, int(cl), float(c), x0, y0, x1, y1))
    if s % 1024 == 0:
        print(f'{s}/{len(paths)} {time.time() - t0:.0f}s', flush=True)

D = pd.DataFrame(rows, columns=['image', 'pass', 'coco_cls', 'conf', 'x0', 'y0', 'x1', 'y1'])
D.to_parquet(os.path.join(TAB, f'det_{which}_{model_name}.parquet'))
print('完成', len(D), '框', f'{time.time() - t0:.0f}s')
