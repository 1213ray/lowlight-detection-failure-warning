"""路徑、類別對應、讀圖。"""
import os

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
TAB = os.path.join(ROOT, '結果', '表')
FIG = os.path.join(ROOT, '結果', '圖')
WEIGHTS = os.path.join(ROOT, '程式', 'weights')
for d in (TAB, FIG, WEIGHTS):
    os.makedirs(d, exist_ok=True)

# ExDark 類別 → COCO 類別編號（YOLO 的 COCO 80 類）
EX2COCO = {'People': 0, 'Bicycle': 1, 'Car': 2, 'Motorbike': 3, 'Bus': 5, 'Boat': 8,
           'Cat': 15, 'Dog': 16, 'Bottle': 39, 'Cup': 41, 'Chair': 56, 'Table': 60}
COCO2EX = {v: k for k, v in EX2COCO.items()}
KEEP_IDS = sorted(COCO2EX)

LIGHT_ORDER = ['Low', 'Shadow', 'Screen', 'Weak', 'Single', 'Object', 'Window', 'Twilight', 'Ambient', 'Strong']
CONF = 0.25   # 判斷「偵測到」的信心門檻
IOU = 0.5     # 判斷「對到」的 IoU 門檻


def load_rgb(path):
    """讀圖成 RGB uint8，不套用 EXIF 旋轉（標註是在原始像素座標上做的）。"""
    with Image.open(path) as im:
        if im.mode != 'RGB':
            im = im.convert('RGB')
        return np.asarray(im).copy()


def iou_matrix(a, b):
    """a: (n,4)、b: (m,4)，格式 x0 y0 x1 y1。"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def greedy_match(gt, gtc, det, detc, conf, iou_thr=IOU):
    """依信心由高到低，把偵測框配給同類別、IoU 最大且還沒被配過的標註框。

    回傳 det_tp（每個偵測框是不是 TP）、gt_hit（每個標註框被配到的偵測框編號，沒有為 -1）、gt_iou。
    """
    order = np.argsort(-conf)
    M = iou_matrix(det, gt)
    gt_hit = -np.ones(len(gt), int)
    gt_iou = np.zeros(len(gt))
    tp = np.zeros(len(det), bool)
    for d in order:
        if len(gt) == 0:
            break
        cand = np.where((gtc == detc[d]) & (gt_hit < 0))[0]
        if len(cand) == 0:
            continue
        j = cand[np.argmax(M[d, cand])]
        if M[d, j] >= iou_thr:
            gt_hit[j] = d
            gt_iou[j] = M[d, j]
            tp[d] = True
    return tp, gt_hit, gt_iou
