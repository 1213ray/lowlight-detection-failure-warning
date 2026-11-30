"""E5：影像流監控。用真實影像組成模擬的影像流：先是較好的光線，之後切換成較差的光線。

監控量（都不需要標註，除了最後的參考）：
- 預測失敗機率（模型訊號＋邏輯斯，E2 的 val／test 預測）
- 平均亮度（影像品質）
- 參考：實際是否失敗（需要人工標註，上線時拿不到）

EWMA（λ = 0.1），單邊往「變差」方向；管制界限 L 由 val 中「較好光線」的影像模擬，讓平均誤報間隔約 370 張。
評估：切換後幾張發出警報（偵測延遲），重複 2,000 次。

用法：python E5_monitor.py <model>
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lowlight.common import FIG, TAB  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')
plt.rcParams['font.family'] = ['Microsoft JhengHei', 'sans-serif']
model = sys.argv[1] if len(sys.argv) > 1 else 'yolov8s'
KEY = '模型訊號|邏輯斯'
P = pd.read_parquet(os.path.join(TAB, f'pred_{model}.parquet'))
img = pd.read_parquet(os.path.join(TAB, f'img_{model}.parquet'))[['image', 'light']]
Q = pd.read_parquet(os.path.join(TAB, 'quality.parquet'))[['image', 'lum_mean']]
P = P.merge(img, on='image').merge(Q, on='image')
GOOD, BAD = ['Ambient', 'Twilight'], ['Low', 'Screen', 'Weak']
LAM, ARL0, N_IN, N_OUT, REPS = 0.1, 370, 200, 300, 2000
rng = np.random.default_rng(2)

# 監控量：越大越差。亮度取負號
STATS = {'預測失敗機率': lambda d: d[KEY].to_numpy(), '平均亮度（取負）': lambda d: -d.lum_mean.to_numpy(),
         '參考：實際失敗（需標註）': lambda d: d.fail.to_numpy().astype(float)}
cal = P[(P.split == 'val') & P.light.isin(GOOD)]
good = P[(P.split == 'test') & P.light.isin(GOOD)]
bad = P[(P.split == 'test') & P.light.isin(BAD)]


def ewma_run(x, mu, sd, L):
    z = mu
    lim = mu + L * sd * np.sqrt(LAM / (2 - LAM))
    for i, v in enumerate(x):
        z = LAM * v + (1 - LAM) * z
        if z > lim:
            return i
    return len(x)


def find_L(x, mu, sd):
    """二分搜尋 L，讓在控狀態下的平均警報間隔約 ARL0（重抽 val 好光線影像）。"""
    lo, hi = 0.5, 5.0
    for _ in range(18):
        L = (lo + hi) / 2
        arl = np.mean([ewma_run(rng.choice(x, 3000), mu, sd, L) for _ in range(300)])
        lo, hi = (L, hi) if arl < ARL0 else (lo, L)
    return (lo + hi) / 2


out = [f'模型 {model}；好光線 {GOOD}：val {len(cal)} 張估界限、test {len(good)} 張；差光線 {BAD}：test {len(bad)} 張',
       f'實際失敗率：好光線 test {good.fail.mean():.3f}、差光線 test {bad.fail.mean():.3f}',
       f'影像流：前 {N_IN} 張好光線，接著 {N_OUT} 張差光線（重抽），重複 {REPS} 次；EWMA λ = {LAM}，目標在控 ARL ≈ {ARL0}']
rows, curves = [], {}
for name, f in STATS.items():
    xc = f(cal)
    mu, sd = xc.mean(), xc.std()
    L = find_L(xc, mu, sd)
    xg, xb = f(good), f(bad)
    delay, early = [], 0
    for r in range(REPS):
        s = np.concatenate([rng.choice(xg, N_IN), rng.choice(xb, N_OUT)])
        a = ewma_run(s, mu, sd, L)
        if a < N_IN:
            early += 1
            a2 = ewma_run(s[N_IN:], mu, sd, L)  # 切換前誤報：從切換點重新開始算延遲
            delay.append(a2)
        else:
            delay.append(a - N_IN)
        if r == 0:
            curves[name] = (s, mu, sd, L)
    d = np.array(delay)
    rows.append(dict(監控量=name, L=L, 切換前誤報比例=early / REPS, 延遲中位數=np.median(d),
                     延遲90分位=np.quantile(d, .9), 沒抓到比例=(d >= N_OUT).mean(),
                     平移量_標準差=(xb.mean() - mu) / sd))
R = pd.DataFrame(rows)
out.append('\n' + R.round(3).to_string(index=False))
out.append('（平移量：差光線的平均比好光線高幾個標準差；延遲 = 切換後第幾張發出警報）')
out.append(f'\n注意：好光線在 val（估界限）與 test（影像流）之間已有差異：平均亮度 val {cal.lum_mean.mean():.3f} vs test {good.lum_mean.mean():.3f}；'
           f'實際失敗率 val {cal.fail.mean():.3f} vs test {good.fail.mean():.3f}；預測失敗機率 val {cal[KEY].mean():.3f} vs test {good[KEY].mean():.3f}。'
           '亮度管制圖在切換前就報警，是因為亮度真的變了，但偵測失敗率沒有變多，對使用者而言是誤報。')
txt = '\n'.join(out)
open(os.path.join(TAB, f'E5_結果_{model}.txt'), 'w', encoding='utf-8').write(txt)
print(txt)

fig, axs = plt.subplots(len(curves), 1, figsize=(10, 7), sharex=True)
for ax, (name, (s, mu, sd, L)) in zip(axs, curves.items()):
    z = np.zeros(len(s))
    zz = mu
    for i, v in enumerate(s):
        zz = LAM * v + (1 - LAM) * zz
        z[i] = zz
    ax.plot(s, '.', ms=2, color='0.7')
    ax.plot(z, color='C3')
    ax.axhline(mu + L * sd * np.sqrt(LAM / (2 - LAM)), color='k', ls='--', lw=1)
    ax.axvline(N_IN, color='C0', lw=1)
    ax.set_title(name, fontsize=10)
axs[-1].set_xlabel(f'影像順序（第 {N_IN} 張起換成差光線）')
fig.suptitle('EWMA 管制圖（一次模擬；虛線 = 管制界限）')
fig.tight_layout()
fig.savefig(os.path.join(FIG, f'E5_管制圖_{model}.png'), dpi=120)
