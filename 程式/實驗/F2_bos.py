"""完整版：框穩定度特徵（參考 BoS，Bounding Box Stability against Feature Dropout）。

做法：在偵測頭的三個輸入特徵圖上做隨機丟棄（dropout，p = 0.15），同一張影像推論 K = 5 次，
和沒有丟棄時的框（信心 ≥ 0.25）比較：
- bos_iou：原本每個框在丟棄後找得到的最大同類 IoU，平均（越低越不穩）
- bos_keep：原本的框在丟棄後還對得到（IoU ≥ 0.5）的比例
- bos_ndiff：丟棄後框數和原本的差（絕對值，平均）
原本沒有框時，bos_iou、bos_keep 定義為 1，另由 bos_ndiff 反映「丟棄後冒出的框」。
只用上線時拿得到的資訊（影像和模型），不用標註。

用法（偵測環境）：python F2_bos.py <model: yolov8s>
輸出：結果/表/bos_<model>.parquet
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lowlight.common import KEEP_IDS, ROOT, TAB, WEIGHTS, iou_matrix, load_rgb  # noqa: E402

P_DROP, K, CONF = 0.15, 5, 0.25


def main():
    model_name = sys.argv[1] if len(sys.argv) > 1 else 'yolov8s'
    os.chdir(WEIGHTS)
    import torch
    import torch.nn.functional as F
    from ultralytics import YOLO

    model = YOLO(model_name + '.pt')
    I = pd.read_parquet(os.path.join(TAB, 'images.parquet'))
    I = I[I.exif_orient == 1].reset_index(drop=True)
    paths = [os.path.join(ROOT, p) for p in I.path]
    kw = dict(imgsz=640, conf=CONF, iou=0.7, max_det=300, classes=KEEP_IDS, verbose=False, half=True)
    model.predict([load_rgb(paths[0])[:, :, ::-1].copy()], **kw)   # 先建好 predictor
    head = model.predictor.model.model.model[-1]                     # Detect

    def drop(mod, args):
        return ([F.dropout(t, p=P_DROP, training=True) for t in args[0]],)

    def boxes(res):
        out = []
        for r in res:
            b = r.boxes
            out.append((b.xyxy.cpu().numpy().astype(float), b.cls.cpu().numpy().astype(int)))
        return out

    rows = []
    t0 = time.time()
    B = 32
    for s in range(0, len(paths), B):
        ims = [np.ascontiguousarray(load_rgb(p)[:, :, ::-1]) for p in paths[s:s + B]]
        base = boxes(model.predict(ims, **kw))
        h = head.register_forward_pre_hook(drop)
        runs = []
        for k in range(K):
            torch.manual_seed(1000 * s + k)
            runs.append(boxes(model.predict(ims, **kw)))
        h.remove()
        for j in range(len(ims)):
            ob, oc = base[j]
            ious, keeps, nd = [], [], []
            for k in range(K):
                db, dc = runs[k][j]
                nd.append(abs(len(db) - len(ob)))
                if len(ob) == 0:
                    ious.append(1.0)
                    keeps.append(1.0)
                    continue
                M = iou_matrix(ob, db)
                M = np.where(oc[:, None] == dc[None, :], M, 0.0) if len(db) else np.zeros((len(ob), 1))
                best = M.max(1)
                ious.append(float(best.mean()))
                keeps.append(float((best >= 0.5).mean()))
            rows.append(dict(image=I.image.iat[s + j], bos_iou=np.mean(ious), bos_keep=np.mean(keeps),
                             bos_ndiff=np.mean(nd)))
        if s % 1024 == 0:
            print(f'{s}/{len(paths)} {time.time() - t0:.0f}s', flush=True)
    R = pd.DataFrame(rows)
    R.to_parquet(os.path.join(TAB, f'bos_{model_name}.parquet'))
    print('完成', len(R), f'{time.time() - t0:.0f}s')
    print(R.describe().round(3).to_string())


if __name__ == '__main__':
    main()
