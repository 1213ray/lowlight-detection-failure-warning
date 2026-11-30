"""把正常光影像模擬成低光：降曝光＋光子雜訊（Poisson）＋讀出雜訊（高斯）＋8 位元量化。"""
import numpy as np


def darken(rgb, seed):
    """rgb: uint8。回傳 (變暗的 uint8, 參數 dict)。參數依 seed 隨機，涵蓋輕微到極暗。"""
    rng = np.random.default_rng(seed)
    k = float(np.exp(rng.uniform(np.log(0.01), np.log(0.3))))   # 曝光倍率
    photons = float(np.exp(rng.uniform(np.log(20), np.log(500))))  # 原圖最亮處對應的光子數
    read = float(rng.uniform(0.001, 0.01))                        # 讀出雜訊（線性尺度）
    x = (rgb.astype(np.float32) / 255.0) ** 2.2                   # 近似轉回線性亮度
    lam = x * k * photons
    y = rng.poisson(lam).astype(np.float32) / photons + rng.normal(0, read, x.shape).astype(np.float32)
    y = np.clip(y, 0, 1) ** (1 / 2.2)
    out = np.round(y * 255).astype(np.uint8)
    return out, dict(k=k, photons=photons, read=read)
