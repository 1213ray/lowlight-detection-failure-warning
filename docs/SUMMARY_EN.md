# Predicting When an Object Detector Fails in Low Light

## Question

A detector deployed at night misses objects, and after deployment nobody has the ground truth. Using only the image and the detector's own output, can we tell that an image is unreliable, set an alarm threshold with a guarantee, and monitor a stream for degradation?

## Approach

| Step | Data and method |
|---|---|
| Detection | COCO-pretrained YOLOv8s on ExDark (7,354 real low-light photos, 10 lighting types); failure = at least one annotated object missed |
| What drives failure | Mixed / GEE logistic regression on 23,686 objects; lighting × indoor/outdoor interaction |
| Predictor | Image-quality features vs model signals; logistic regression and gradient boosting; paired bootstrap |
| Threshold | Conformal risk control on the validation set |
| Robustness | Leave-one-lighting-out; simulated darkness on COCO → real low light |
| Monitoring | EWMA control chart on the predicted failure probability |
| Full version | Box stability under feature dropout (BoS), a detector fine-tuned on ExDark, denoising before detection, PPE classes from SH17 |

## Main results

1. **Image quality barely predicts failure** (AUROC 0.57); **model signals do** (0.82). The number of hesitant boxes (confidence 0.10–0.25) is the strongest signal.
2. **Conformal thresholds** kept the missed-failure rate at the target within the same environment; calibrating on simulated darkness doubled it on real photos.
3. **Workload:** catching 94% of severe failures required reviewing 62% of images.
4. **Monitoring:** the EWMA chart raised an alarm 26–39 images after lighting got worse, as fast as a chart that needs labels; a brightness chart kept giving false alarms.
5. **BoS** carried information on its own (AUROC 0.65–0.75) but added nothing to the model signals, at five extra inference passes per image.
6. **Fine-tuning on ExDark** raised test mAP50 from 0.61 to 0.71, yet 42% of images still had a miss, and the predictor kept working (model signals 0.80).
7. **Denoising** (Gaussian or vectorial ROF) did not improve detection, and the predictor stayed calibrated.
8. **Minority classes are more fragile.** On SH17 with simulated darkness (exposure 25%), person recall was 0.54 but helmet and safety-vest recall was 0.02. The ExDark predictor still ranked person failures well on another dataset and detector (AUROC 0.79–0.84), but its probabilities underestimated helmet/vest failure by 34–39 points, so minority classes need their own calibration.
9. **Missing labels:** at least 12% of 200 checked images had an unlabeled object the detector could see, so only misses were used to define failure.

All main statistics were cross-checked in R.

## Limitations

ExDark lighting types are human categories, not measured illuminance; the monitoring stream is resampled from photos, not a video; the simulated darkness is harsher than real night photos; novelty was checked at the abstract level only.

## Data

Loh & Chan, ExDark (non-commercial research and education; images not redistributed). COCO val2017 (annotations CC BY 4.0). Ahmad & Rahimi, SH17 PPE dataset (CC BY-NC-SA 4.0) and the authors' YOLOv8s weights.
