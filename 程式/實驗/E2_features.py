"""算每張影像的影像品質與模型訊號特徵。

用法：python E2_features.py <model>
輸出：結果/表/quality.parquet（只算一次）、signals_<model>.parquet
"""
import os
import sys
import time

import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lowlight.common import ROOT, TAB  # noqa: E402
from lowlight.features import model_signals, quality  # noqa: E402

model = sys.argv[1] if len(sys.argv) > 1 else 'yolov8s'
I = pd.read_parquet(os.path.join(TAB, 'images.parquet'))
I = I[I.exif_orient == 1]
qp = os.path.join(TAB, 'quality.parquet')
t0 = time.time()
if not os.path.exists(qp):
    Q = Parallel(n_jobs=16)(delayed(quality)(os.path.join(ROOT, p)) for p in I.path)
    Q = pd.DataFrame(Q)
    Q.insert(0, 'image', I.image.to_numpy())
    Q.to_parquet(qp)
    print('影像品質', len(Q), f'{time.time() - t0:.0f}s')
D = pd.read_parquet(os.path.join(TAB, f'det_exdark_{model}.parquet'))
M = model_signals(D, I)
M.to_parquet(os.path.join(TAB, f'signals_{model}.parquet'))
print('模型訊號', len(M), f'{time.time() - t0:.0f}s')
print(M.describe().T.round(3).to_string())
