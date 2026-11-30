# 程式

## 環境

| 用途 | Python | 內容 |
|---|---|---|
| 偵測、特徵（`E0_detect`、`E0_eval`、`E0c`、`E2_features`、`E4b_coco_detect`） | PyTorch 虛擬環境（venv） | PyTorch 2.14（CUDA 13.0）、ultralytics 8.4、opencv |
| 統計、預警器（`E1`、`E2_predict`、`E2b`、`E3`、`E4a`、`E4b_sim2real`、`E5`、`G_database`） | Anaconda | statsmodels、scikit-learn |

統計分開跑的原因：新環境裡 statsmodels 的一個 DLL 被 Windows 的應用程式控制原則擋下，Anaconda 的可以用。

YOLO 權重第一次執行時自動下載到 `weights/`。GPU：RTX 3090。

## 執行順序

在 `實驗/` 裡執行，`<m>` 是 `yolov8s` 或 `yolov8m`。時間是實測。

| 順序 | 程式 | 做什麼 | 時間 |
|---|---|---|---|
| 1 | `prep_exdark.py` | 影像表、物體表、資料檢查 | 1 分 |
| 2 | `E0_detect.py <m> exdark` | 偵測（原圖、翻轉、縮小三種推論） | 4 分 |
| 3 | `E0_eval.py <m>` | 比對標註、mAP、抽查圖 | 1 分 |
| 4 | `E0c_truck_check.py <m>` | 敏感度：卡車算不算 Car | 2 分 |
| 5 | `E1_factors.py <m>` | 失敗和光線、大小的關係 | 1 分 |
| 6 | `E2_features.py <m>` | 影像品質與模型訊號特徵 | 2 分 |
| 7 | `E2_predict.py <m>` | 預警器、bootstrap 比較 | 2 分 |
| 8 | `E2b_sensitivity.py <m>` | 是否只在猜物體數 | 1 分 |
| 9 | `E3_threshold.py <m>` | 共形門檻、風險–覆蓋 | 2 分 |
| 10 | `E4a_leave_one_light.py <m>` | 留一類光線 | 幾秒 |
| 11 | `E4b_coco_detect.py <m>` → `E4b_sim2real.py <m>` | COCO 正常光與模擬變暗 | 7 分＋1 分 |
| 12 | `E5_monitor.py <m>` | EWMA 管制圖 | 3 分 |
| 13 | `G_database.py` | SQLite 與 SQL 查詢 | 幾秒 |

亂數種子固定，重跑結果應相同。

## 共用程式 `lowlight/`

| 檔案 | 內容 |
|---|---|
| `common.py` | 路徑、類別對應（ExDark ↔ COCO）、讀圖、IoU、配對 |
| `evaluate.py` | 物體與影像層級的比對、AP |
| `features.py` | 影像品質特徵、模型訊號特徵 |
| `darken.py` | 模擬低光（降曝光、光子雜訊、讀出雜訊） |

## 完整版（2026/11/30 補）

| 順序 | 程式 | 環境 | 做什麼 |
|---|---|---|---|
| 14 | `E0b_missing_labels.py sheets` → 目視判斷填 `E0b_漏標判斷.csv` → `E0b_missing_labels.py summary` | 統計 | 抽 200 張檢查漏標 |
| 15 | `F1_finetune.py` | 偵測 | 在 ExDark 訓練集微調 YOLOv8s，存成 `weights/yolov8s_ft.pt` |
| 16 | `E0_detect.py yolov8s_ft exdark` → `E0_eval.py yolov8s_ft` → `E2_features.py yolov8s_ft` | 偵測 | 微調模型的偵測、比對、特徵 |
| 17 | `F2_bos.py yolov8s` | 偵測 | 框穩定度（特徵丟棄 5 次） |
| 18 | `F4_denoise.py yolov8s` | 偵測 | 測試集高斯／向量 ROF 去雜訊後重新偵測 |
| 19 | `F3_analysis.py` | 統計 | BoS、微調對照、去雜訊的分析 |
| 20 | `F5_sh17_detect.py` → `F6_sh17_analysis.py` | 偵測 → 統計 | SH17 安全裝備模擬變暗 |
| 21 | `Rscript R核對.R`（在 `結果/表` 執行） | R | 混合效果邏輯斯迴歸、交互作用、AUROC 的 R 核對 |

`run_full.sh` 依序跑 15–18、20 的偵測部分；遇到 Windows 應用程式控制偶發擋下 torch 的 DLL（WinError 4551）會自動重試。

Windows 上用多個資料載入行程時，主程式要放在 `if __name__ == '__main__':` 底下，否則子行程會重新執行整個程式。
