"""完整版：在 ExDark 訓練集上微調 YOLOv8s，當作「COCO 預訓練、不微調」的對照。

做法：
- 只用原作者的 train（2,998 張）訓練、val（1,798 張）挑最佳權重；test 完全不碰。
- 標註沿用 COCO 的類別編號（People→0、Car→2 …），模型輸出和預訓練版一樣是 COCO 80 類，
  後面的比對、特徵、預警器程式不用改，只要把模型名稱換成 yolov8s_ft。
- 影像用硬連結放進 YOLO 需要的 images/ 資料夾，不複製也不轉傳（ExDark 授權不能重新打包）。
- 剔除 EXIF 有旋轉標記的 8 張、沒有標註的 1 張，和其他實驗一致。

用法（偵測環境）：python F1_finetune.py
輸出：程式/weights/yolov8s_ft.pt、結果/表/F1_訓練紀錄.csv
"""
import os
import shutil
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lowlight.common import EX2COCO, ROOT, TAB, WEIGHTS  # noqa: E402



def main():
    WORK = os.path.join(ROOT, '資料', 'yolo_exdark')
    I = pd.read_parquet(os.path.join(TAB, 'images.parquet'))
    O = pd.read_parquet(os.path.join(TAB, 'objects.parquet'))
    I = I[(I.exif_orient == 1) & (I.n_obj > 0)]

    for split in ('train', 'val'):
        os.makedirs(os.path.join(WORK, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(WORK, 'labels', split), exist_ok=True)

    n = {'train': 0, 'val': 0}
    for r in I.itertuples():
        if r.split not in n:
            continue
        src = os.path.join(ROOT, r.path)
        dst = os.path.join(WORK, 'images', r.split, r.image)
        if not os.path.exists(dst):
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        o = O[O.image == r.image]
        lines = []
        for b in o.itertuples():
            cx = (b.x0 + b.x1) / 2 / r.w
            cy = (b.y0 + b.y1) / 2 / r.h
            bw = (b.x1 - b.x0) / r.w
            bh = (b.y1 - b.y0) / r.h
            if bw <= 0 or bh <= 0:
                continue
            lines.append(f'{EX2COCO[b.cls]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}')
        stem = os.path.splitext(r.image)[0]
        with open(os.path.join(WORK, 'labels', r.split, stem + '.txt'), 'w') as f:
            f.write('\n'.join(lines))
        n[r.split] += 1
    print('影像數', n, flush=True)

    os.chdir(WEIGHTS)
    from ultralytics import YOLO  # noqa: E402

    model = YOLO('yolov8s.pt')
    names = model.names
    yaml_path = os.path.join(WORK, 'exdark.yaml')
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(f'path: {WORK}\ntrain: images/train\nval: images/val\nnames:\n')
        for k in sorted(names):
            f.write(f'  {k}: {names[k]}\n')

    res = model.train(data=yaml_path, epochs=50, imgsz=640, batch=32, seed=0, deterministic=True,
                      patience=15, project=os.path.join(WORK, 'runs'), name='ft', exist_ok=True,
                      workers=4, verbose=False, plots=False)
    best = os.path.join(WORK, 'runs', 'ft', 'weights', 'best.pt')
    shutil.copy2(best, os.path.join(WEIGHTS, 'yolov8s_ft.pt'))
    log = os.path.join(WORK, 'runs', 'ft', 'results.csv')
    if os.path.exists(log):
        shutil.copy2(log, os.path.join(TAB, 'F1_訓練紀錄.csv'))
    print('完成，權重存到 weights/yolov8s_ft.pt', flush=True)


if __name__ == '__main__':  # Windows 的資料載入子行程會重新匯入本檔，必須有這行
    main()
