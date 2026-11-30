"""完整版 E6：夜間影像先去雜訊，偵測率會變多少？預警器的校準還準不準？

只用測試集（2,558 張），兩種去雜訊：
- 高斯：每個顏色通道 σ = 1 px
- 向量 ROF（三個顏色一起算 TV，和向量 ROF 專題同一個模型）：能量 w·TV(u) + ½‖u − f‖²，
  w = 1.5 × 這張影像估到的雜訊標準差（quality.parquet 的 noise_sigma），在 GPU 上用 Chambolle–Pock 迭代 200 次
去雜訊後跑和 E0 一樣的三種推論（原圖、翻轉、縮小 512），並重算影像品質特徵，給 F3 分析用。

用法（偵測環境）：python F4_denoise.py <model: yolov8s>
輸出：結果/表/det_test_<method>_<model>.parquet、quality_test_<method>.parquet
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lowlight.common import KEEP_IDS, ROOT, TAB, WEIGHTS, load_rgb  # noqa: E402
from lowlight.features import quality_arr  # noqa: E402


def main():
    model_name = sys.argv[1] if len(sys.argv) > 1 else 'yolov8s'
    os.chdir(WEIGHTS)
    import torch
    import torch.nn.functional as F
    from ultralytics import YOLO

    dev = 'cuda'

    def grad(u):
        gx = torch.zeros_like(u)
        gy = torch.zeros_like(u)
        gx[..., :, :-1] = u[..., :, 1:] - u[..., :, :-1]
        gy[..., :-1, :] = u[..., 1:, :] - u[..., :-1, :]
        return gx, gy

    def div(px, py):
        dx = torch.zeros_like(px)
        dy = torch.zeros_like(py)
        dx[..., :, 0] = px[..., :, 0]
        dx[..., :, 1:-1] = px[..., :, 1:-1] - px[..., :, :-2]
        dx[..., :, -1] = -px[..., :, -2]
        dy[..., 0, :] = py[..., 0, :]
        dy[..., 1:-1, :] = py[..., 1:-1, :] - py[..., :-2, :]
        dy[..., -1, :] = -py[..., -2, :]
        return dx + dy

    def vrof(f, w, n_iter=200):
        """f: (3, H, W)，0–1。向量 TV：每個像素把三通道、兩方向的梯度當同一個向量。"""
        tau = sigma = 1 / np.sqrt(8)
        u = f.clone()
        ub = f.clone()
        px = torch.zeros_like(f)
        py = torch.zeros_like(f)
        for _ in range(n_iter):
            gx, gy = grad(ub)
            px = px + sigma * gx
            py = py + sigma * gy
            nrm = torch.sqrt((px ** 2 + py ** 2).sum(0, keepdim=True))
            scale = torch.clamp(nrm / w, min=1.0)
            px, py = px / scale, py / scale
            un = (u + tau * div(px, py) + tau * f) / (1 + tau)
            ub = 2 * un - u
            u = un
        return u.clamp(0, 1)

    def gauss(f, s=1.0):
        r = int(np.ceil(3 * s))
        x = torch.arange(-r, r + 1, device=dev, dtype=f.dtype)
        k = torch.exp(-x ** 2 / (2 * s * s))
        k = k / k.sum()
        g = f[:, None]
        g = F.conv2d(F.pad(g, (r, r, 0, 0), mode='replicate'), k.view(1, 1, 1, -1))
        g = F.conv2d(F.pad(g, (0, 0, r, r), mode='replicate'), k.view(1, 1, -1, 1))
        return g[:, 0]

    model = YOLO(model_name + '.pt')
    I = pd.read_parquet(os.path.join(TAB, 'images.parquet'))
    I = I[(I.exif_orient == 1) & (I.split == 'test')].reset_index(drop=True)
    Q = pd.read_parquet(os.path.join(TAB, 'quality.parquet')).set_index('image')
    PASSES = [('orig', 640, False), ('flip', 640, True), ('s512', 512, False)]
    t0 = time.time()
    for method in ('gaussian', 'rof'):
        rows, qrows = [], []
        B = 16
        for s in range(0, len(I), B):
            chunk = I.iloc[s:s + B]
            ims = []
            for r in chunk.itertuples():
                rgb = load_rgb(os.path.join(ROOT, r.path))
                f = torch.from_numpy(rgb).to(dev).permute(2, 0, 1).float() / 255
                with torch.no_grad():
                    if method == 'gaussian':
                        u = gauss(f)
                    else:
                        w = float(np.clip(1.5 * Q.loc[r.image, 'noise_sigma'], 0.002, 0.05))
                        u = vrof(f, w)
                out = (u.permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
                ims.append(out)
                q = quality_arr(out)
                q['image'] = r.image
                qrows.append(q)
            for pname, sz, flip in PASSES:
                batch = [np.ascontiguousarray((im[:, ::-1] if flip else im)[:, :, ::-1]) for im in ims]
                res = model.predict(batch, imgsz=sz, conf=0.001, iou=0.7, max_det=300, classes=KEEP_IDS,
                                    verbose=False, half=True)
                for k, rr in enumerate(res):
                    b = rr.boxes
                    xyxy = b.xyxy.cpu().numpy().astype(float)
                    if flip and len(xyxy):
                        W = ims[k].shape[1]
                        xyxy[:, [0, 2]] = W - xyxy[:, [2, 0]]
                    for (x0, y0, x1, y1), c, cl in zip(xyxy, b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)):
                        rows.append((chunk.image.iat[k], pname, int(cl), float(c), x0, y0, x1, y1))
            if s % 512 == 0:
                print(f'{method} {s}/{len(I)} {time.time() - t0:.0f}s', flush=True)
        pd.DataFrame(rows, columns=['image', 'pass', 'coco_cls', 'conf', 'x0', 'y0', 'x1', 'y1']).to_parquet(
            os.path.join(TAB, f'det_test_{method}_{model_name}.parquet'))
        Qd = pd.DataFrame(qrows)
        Qd[['image'] + [c for c in Qd.columns if c != 'image']].to_parquet(os.path.join(TAB, f'quality_test_{method}.parquet'))
        print(method, '完成', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
