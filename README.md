# Predicting When an Object Detector Fails in Low Light

**English** | [繁體中文](README.zh-TW.md)

An object detector deployed at night misses objects, and after deployment there is no ground truth to tell when it happens. This project asks: **using only the image and the detector's own output, can we predict that an image is unreliable before anyone checks it**, how should the alarm threshold be set, and can we monitor a stream of images for degradation?

![Failure predictor: image quality vs model signals](結果/圖/E2_預警器_yolov8s.png)

## Setup

- **Detector:** COCO-pretrained YOLOv8s (YOLOv8m as a robustness check), not fine-tuned for the main study.
- **Data:** ExDark, 7,354 real low-light photos in 10 lighting types, 12 classes, 23,686 boxes. The authors' train / val / test split is used (2,998 / 1,798 / 2,558).
- **Failure:** at least one annotated object in the image is not detected (confidence ≥ 0.25, IoU ≥ 0.5, same class). Only misses are used because annotations can be incomplete.
- **Predictor inputs** (all available at deployment): 11 image-quality features (brightness, noise, blur, …) and 10 model signals (confidence, number of uncertain boxes with confidence 0.10–0.25, flip and rescale agreement, …).

## Main results

1. **Image quality barely predicts failure:** AUROC 0.56–0.57, the same as knowing the lighting type.
2. **Model signals do:** AUROC 0.82 (0.78 after removing images with no detections at all). The strongest signal is the number of hesitant boxes.
3. **Threshold with a guarantee:** conformal risk control kept the missed-failure rate at the target on average, but only within the same environment; calibrating on simulated darkness doubled the miss rate on real images.
4. **Workload:** to catch 94% of severe failures (recall < 0.5), 62% of images need review; in the released images severe failures drop from 25% to 3.8%.
5. **Stream monitoring:** an EWMA control chart on the predicted failure probability raised an alarm 26–39 images after the lighting got worse, as fast as a chart on true failures that needs labels; a brightness chart gave false alarms.
6. **Missing labels:** in 200 checked images, at least 12% (95% CI 8–17%) had an unlabeled object that the detector could see; 5.7% of objects were unlabeled (a lower bound).
7. **Box stability (BoS)** under feature dropout carried information on its own but added nothing to the model signals (AUROC change −0.001).
8. **Fine-tuning on ExDark** raised test mAP50 from 0.61 to 0.71, yet 42% of images still had a miss; the predictor kept working (model signals 0.80).
9. **Denoising** (Gaussian or vectorial ROF on the GPU) did not improve detection; the predictor stayed calibrated.
10. **Minority classes (SH17 helmets and vests) are far more fragile in the dark:** at 25% exposure, person recall was 0.54 but PPE recall 0.02. The ExDark predictor's ranking transferred to another dataset and detector (AUROC 0.79–0.84 for persons), but its probabilities underestimated PPE failure by 34–39 points.

All main statistics were cross-checked in R ([程式/R核對.R](程式/R核對.R)).

## Repository layout

| Folder | Content |
|---|---|
| `程式/lowlight/` | Paths and class mapping, matching and AP, features, simulated darkening |
| `程式/實驗/` | Experiments E0–E5 and the full-version scripts F1–F6; run order in [程式/README.md](程式/README.md) |
| `結果/表/`, `結果/圖/` | Result summaries and charts. Figures that show dataset images are not included |
| `docs/` | Full results report, plan, literature notes, talk script (Chinese); one-page English summary in [docs/SUMMARY_EN.md](docs/SUMMARY_EN.md) |

## Reproduce

Two Python environments were used: one with PyTorch + ultralytics for detection, one with statsmodels + scikit-learn for statistics (see [程式/README.md](程式/README.md)). Download the data below into `資料/` as described in [資料/README.md](資料/README.md). YOLO weights download automatically.

## Limitations

- ExDark lighting types are human categories, not measured illuminance; Shadow has only 56 images.
- The image stream for monitoring is resampled from real photos, not a continuous video.
- The simulated darkening is harsher than real night photos.
- Only a few related papers were read in full; novelty has been checked at the abstract level only.

## Data (not included)

- Loh & Chan, Exclusively Dark (ExDark) dataset: non-commercial research and education only; images must not be redistributed.
- COCO val2017 (annotations CC BY 4.0).
- SH17 PPE dataset (Ahmad & Rahimi, CC BY-NC-SA 4.0), Roboflow export mirrored on Hugging Face; the authors' released YOLOv8s weights.

Learning project by Cheng-Rui Jiang (Applied Mathematics, National Sun Yat-sen University), 2026.
