"""預警器的輸入：影像品質、模型訊號。都只用上線時拿得到的資訊。"""
import numpy as np
import pandas as pd
from PIL import Image

from .common import IOU, greedy_match, load_rgb

QUALITY = ['lum_mean', 'lum_std', 'lum_p05', 'lum_p50', 'lum_p95', 'dark_frac', 'sat_frac',
           'noise_sigma', 'blur_lapvar', 'grad_mean', 'colorful']
MODEL = ['n_det', 'max_conf', 'mean_conf', 'n_mid', 'mid_ratio', 'small_det_frac',
         'flip_agree', 'scale_agree', 'flip_ndiff', 'scale_ndiff']


def quality(path):
    return quality_arr(load_rgb(path))


def quality_arr(rgb_uint8):
    a = rgb_uint8.astype(np.float32) / 255.0
    Y = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    # 雜訊：最細一層 Haar 對角係數的 MAD（在原解析度上算）
    h, w = Y.shape
    Yc = Y[:h // 2 * 2, :w // 2 * 2]
    hh = (Yc[0::2, 0::2] - Yc[0::2, 1::2] - Yc[1::2, 0::2] + Yc[1::2, 1::2]) / 2
    noise = float(np.median(np.abs(hh - np.median(hh))) / 0.6745)
    # 模糊、梯度：縮到寬 640 再算，讓不同解析度可比
    s = 640 / max(w, 1)
    if s < 1:
        Ys = np.asarray(Image.fromarray((Y * 255).astype(np.uint8)).resize((640, max(int(h * s), 1)), Image.BILINEAR),
                        np.float32) / 255
    else:
        Ys = Y
    lap = (-4 * Ys[1:-1, 1:-1] + Ys[:-2, 1:-1] + Ys[2:, 1:-1] + Ys[1:-1, :-2] + Ys[1:-1, 2:])
    gx = np.diff(Ys, axis=1)[:-1]
    gy = np.diff(Ys, axis=0)[:, :-1]
    rg = a[..., 0] - a[..., 1]
    yb = 0.5 * (a[..., 0] + a[..., 1]) - a[..., 2]
    col = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
    q = np.quantile(Y, [.05, .5, .95])
    return dict(lum_mean=float(Y.mean()), lum_std=float(Y.std()), lum_p05=float(q[0]), lum_p50=float(q[1]),
                lum_p95=float(q[2]), dark_frac=float((Y < 0.05).mean()), sat_frac=float((Y > 0.95).mean()),
                noise_sigma=noise, blur_lapvar=float(lap.var()), grad_mean=float(np.hypot(gx, gy).mean()),
                colorful=col)


def _agree(a, ac, b, bc, bconf):
    """a 的每個框，在 b（信心 ≥ 0.1）裡有沒有同類、IoU ≥ 0.5 的框。"""
    if len(a) == 0:
        return np.nan
    keep = bconf >= 0.1
    tp, _, _ = greedy_match(b[keep], bc[keep], a, ac, np.ones(len(a)), IOU)
    return float(tp.mean())


def model_signals(det, images):
    """det：E0 的偵測表；images：含 image、w、h。"""
    WH = dict(zip(images.image, zip(images.w, images.h)))
    g = {k: dict(tuple(v.groupby('pass'))) for k, v in det.groupby('image')}
    rows = []
    empty = pd.DataFrame(columns=det.columns)
    for im in images.image:
        p = g.get(im, {})
        o = p.get('orig', empty)
        f = p.get('flip', empty)
        s = p.get('s512', empty)
        W, H = WH[im]
        o25 = o[o.conf >= 0.25]
        mid = o[(o.conf >= 0.10) & (o.conf < 0.25)]
        bx = lambda d: d[['x0', 'y0', 'x1', 'y1']].to_numpy(float)
        area = ((o25.x1 - o25.x0) * (o25.y1 - o25.y0) / (W * H)).to_numpy()
        f25, s25 = f[f.conf >= 0.25], s[s.conf >= 0.25]
        rows.append(dict(
            image=im, n_det=len(o25), max_conf=float(o.conf.max()) if len(o) else 0.0,
            mean_conf=float(o25.conf.mean()) if len(o25) else 0.0, n_mid=len(mid),
            mid_ratio=len(mid) / (len(o25) + len(mid) + 1),
            small_det_frac=float((area < 0.01).mean()) if len(area) else 0.0,
            flip_agree=_agree(bx(o25), o25.coco_cls.to_numpy(), bx(f), f.coco_cls.to_numpy(), f.conf.to_numpy()),
            scale_agree=_agree(bx(o25), o25.coco_cls.to_numpy(), bx(s), s.coco_cls.to_numpy(), s.conf.to_numpy()),
            flip_ndiff=abs(len(o25) - len(f25)), scale_ndiff=abs(len(o25) - len(s25))))
    M = pd.DataFrame(rows)
    # 沒有偵測到任何框時，一致性定義為 1（沒有東西可以不一致），另外由 n_det = 0 表示
    M[['flip_agree', 'scale_agree']] = M[['flip_agree', 'scale_agree']].fillna(1.0)
    return M
