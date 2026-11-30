"""比對偵測框和標註：物體層級、影像層級、AP。"""
import numpy as np
import pandas as pd

from .common import CONF, EX2COCO, IOU, greedy_match


def match_all(images, objects, det, pass_name='orig', conf=CONF, iou_thr=IOU):
    """回傳 (物體表, 影像表)。

    物體表：每個標註框有沒有被偵測到（信心 ≥ conf、IoU ≥ iou_thr、同類別）。
    影像表：漏檢數、誤檢數、召回率、失敗（至少漏一個）。
    """
    d = det[(det['pass'] == pass_name) & (det.conf >= conf)]
    dg = dict(tuple(d.groupby('image')))
    og = dict(tuple(objects.groupby('image')))
    orows, irows = [], []
    for im in images.image:
        g = og.get(im)
        gt = g[['x0', 'y0', 'x1', 'y1']].to_numpy() if g is not None else np.zeros((0, 4))
        gtc = g.cls.map(EX2COCO).to_numpy() if g is not None else np.zeros(0, int)
        dd = dg.get(im)
        db = dd[['x0', 'y0', 'x1', 'y1']].to_numpy() if dd is not None else np.zeros((0, 4))
        dc = dd.coco_cls.to_numpy() if dd is not None else np.zeros(0, int)
        cf = dd.conf.to_numpy() if dd is not None else np.zeros(0)
        tp, hit, giou = greedy_match(gt, gtc, db, dc, cf, iou_thr)
        if g is not None:
            for k in range(len(gt)):
                orows.append((im, int(g.obj.iat[k]), g.cls.iat[k], g.rel_area.iat[k], hit[k] >= 0, giou[k],
                              cf[hit[k]] if hit[k] >= 0 else np.nan))
        n_gt, n_hit = len(gt), int((hit >= 0).sum())
        irows.append((im, n_gt, n_hit, n_gt - n_hit, int((~tp).sum()), len(db)))
    O = pd.DataFrame(orows, columns=['image', 'obj', 'cls', 'rel_area', 'detected', 'iou', 'det_conf'])
    I = pd.DataFrame(irows, columns=['image', 'n_gt', 'n_hit', 'n_miss', 'n_fp', 'n_det'])
    I['recall'] = I.n_hit / I.n_gt.where(I.n_gt > 0)
    I['fail'] = (I.n_miss > 0).astype(int)
    return O, I


def ap_by_class(images, objects, det, pass_name='orig', iou_thr=IOU):
    """VOC 式 AP（全點內插），每類一個值；用所有信心的框。"""
    d = det[det['pass'] == pass_name]
    keep = set(images.image)
    d = d[d.image.isin(keep)]
    o = objects[objects.image.isin(keep)]
    out = {}
    dg = dict(tuple(d.groupby('image')))
    og = dict(tuple(o.groupby('image')))
    for ex, cid in EX2COCO.items():
        recs = []
        npos = int((o.cls == ex).sum())
        for im in keep:
            dd = dg.get(im)
            if dd is None:
                continue
            dd = dd[dd.coco_cls == cid]
            if len(dd) == 0:
                continue
            g = og.get(im)
            g = g[g.cls == ex] if g is not None else None
            gt = g[['x0', 'y0', 'x1', 'y1']].to_numpy() if g is not None else np.zeros((0, 4))
            tp, _, _ = greedy_match(gt, np.full(len(gt), cid), dd[['x0', 'y0', 'x1', 'y1']].to_numpy(),
                                    dd.coco_cls.to_numpy(), dd.conf.to_numpy(), iou_thr)
            recs += list(zip(dd.conf.to_numpy(), tp))
        if npos == 0:
            continue
        recs.sort(key=lambda x: -x[0])
        tpc = np.cumsum([r[1] for r in recs])
        fpc = np.cumsum([not r[1] for r in recs])
        rec = tpc / npos
        prec = tpc / np.maximum(tpc + fpc, 1)
        mrec = np.concatenate([[0], rec, [1]])
        mpre = np.concatenate([[0], prec, [0]])
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        out[ex] = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return out
