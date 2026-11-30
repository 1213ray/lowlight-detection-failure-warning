"""完整版 E7：工地安全裝備（SH17）模擬變暗後偵測，給 F6 分析「預警器能不能用在少數類別」。

資料：SH17 的 Roboflow 轉載（Hugging Face：fathansanum/SH-17-Dataset），已被拉伸成 640×640。
用它的 valid（1,619 張）：張數和官方測試集 1,620 張相符，推測就是官方測試集。
偵測器：SH17 作者釋出的 YOLOv8s 權重（在官方訓練集上訓練），所以評估影像沒被訓練看過（依上述推測）。
每張影像做三個版本：原圖、輕度變暗、中度變暗，共 4,857 張。
第一版用 lowlight/darken.py 的隨機參數（曝光 1%–30%），變暗後人的召回率只剩 4%、幾乎全部失敗，
無法評估預警器，所以改成固定的兩級：輕度（曝光 25%、光子 600、讀出雜訊 0.002）、中度（曝光 15%、光子 400、讀出雜訊 0.002）。抽 64 張試跑：人的召回率原圖 0.90、輕度 0.58、中度 0.34（曝光 8% 時只剩 0.06，太強）。
每個版本跑三種推論（原圖、翻轉、縮小 512），並算影像品質特徵。

用法（偵測環境）：python F5_sh17_detect.py
輸出：結果/表/sh17_images.parquet、sh17_objects.parquet、det_sh17.parquet、sh17_quality.parquet
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lowlight.common import ROOT, TAB, WEIGHTS, load_rgb  # noqa: E402
from lowlight.features import quality_arr  # noqa: E402

SRC = os.path.join(ROOT, '資料', 'SH17_raw', 'SH17-dataset-1', 'valid')
LEVELS = {'dark1': (0.25, 600.0, 0.002), 'dark2': (0.15, 400.0, 0.002)}


def darken_fixed(rgb, k, photons, read, seed):
    """和 lowlight/darken.py 同一個模型（降曝光＋光子雜訊＋讀出雜訊），但參數固定。"""
    rng = np.random.default_rng(seed)
    x = (rgb.astype(np.float32) / 255.0) ** 2.2
    y = rng.poisson(x * k * photons).astype(np.float32) / photons + rng.normal(0, read, x.shape).astype(np.float32)
    y = np.clip(y, 0, 1) ** (1 / 2.2)
    return np.round(y * 255).astype(np.uint8)


def main():
    os.chdir(WEIGHTS)
    from ultralytics import YOLO
    model = YOLO('sh17_yolov8s.pt')
    print('類別', model.names, flush=True)
    meta = json.load(open(os.path.join(SRC, '_annotations.coco.json'), encoding='utf-8'))
    cats = {c['id']: c['name'] for c in meta['categories']}
    imgs = pd.DataFrame(meta['images'])
    objs = pd.DataFrame(meta['annotations'])
    objs['label'] = objs.category_id.map(cats)
    objs[['x0', 'y0']] = pd.DataFrame(objs.bbox.tolist())[[0, 1]].to_numpy()
    objs['x1'] = objs.x0 + pd.DataFrame(objs.bbox.tolist())[2]
    objs['y1'] = objs.y0 + pd.DataFrame(objs.bbox.tolist())[3]
    objs = objs.merge(imgs[['id', 'file_name']].rename(columns={'id': 'image_id'}), on='image_id')
    objs[['file_name', 'label', 'x0', 'y0', 'x1', 'y1']].to_parquet(os.path.join(TAB, 'sh17_objects.parquet'))

    PASSES = [('orig', 640, False), ('flip', 640, True), ('s512', 512, False)]
    rows, qrows, irows = [], [], []
    t0 = time.time()
    B = 16
    names = list(imgs.file_name)
    for s in range(0, len(names), B):
        batch_ims, keys = [], []
        for k, fn in enumerate(names[s:s + B]):
            rgb = load_rgb(os.path.join(SRC, fn))
            idx = s + k
            versions = [('orig', rgb, dict(k=1.0, photons=np.nan, read=0.0))]
            for v, (kk, ph, rd) in LEVELS.items():
                d = darken_fixed(rgb, kk, ph, rd, 170000 + 10 * idx + int(v[-1]))
                versions.append((v, d, dict(k=kk, photons=ph, read=rd)))
            for vname, im, prm in versions:
                key = f'{fn}|{vname}'
                keys.append(key)
                batch_ims.append(im)
                q = quality_arr(im)
                q['sample'] = key
                qrows.append(q)
                irows.append(dict(sample=key, file_name=fn, version=vname, **prm))
        for pname, sz, flip in PASSES:
            batch = [np.ascontiguousarray((im[:, ::-1] if flip else im)[:, :, ::-1]) for im in batch_ims]
            res = model.predict(batch, imgsz=sz, conf=0.001, iou=0.7, max_det=300, verbose=False, half=True)
            for k, r in enumerate(res):
                b = r.boxes
                xyxy = b.xyxy.cpu().numpy().astype(float)
                if flip and len(xyxy):
                    W = batch_ims[k].shape[1]
                    xyxy[:, [0, 2]] = W - xyxy[:, [2, 0]]
                for (x0, y0, x1, y1), c, cl in zip(xyxy, b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)):
                    rows.append((keys[k], pname, int(cl), float(c), x0, y0, x1, y1))
        if s % 320 == 0:
            print(f'{s}/{len(names)} {time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(rows, columns=['image', 'pass', 'coco_cls', 'conf', 'x0', 'y0', 'x1', 'y1']).to_parquet(
        os.path.join(TAB, 'det_sh17.parquet'))
    Qd = pd.DataFrame(qrows)
    Qd[['sample'] + [c for c in Qd.columns if c != 'sample']].to_parquet(os.path.join(TAB, 'sh17_quality.parquet'))
    pd.DataFrame(irows).to_parquet(os.path.join(TAB, 'sh17_images.parquet'))
    print('完成', f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
