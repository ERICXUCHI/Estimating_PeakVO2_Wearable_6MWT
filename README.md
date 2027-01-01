# Estimating Peak Oxygen Uptake from Multimodal Wearable Signals during a Standard Six-minute Walk Test

Participant-level regression using ECG, PPG, bilateral ankle IMU signals,
demographics, and conventional six-minute walk measurements.

![Overview of MOVE-VO2](/imgs/model.png)

## Model

| Pathway                | Implementation                                                                                       |
| ---------------------- | ---------------------------------------------------------------------------------------------------- |
| ECG-PPG interaction    | 36 ten-second windows, 16/32/48 convolutional channels, 48-dimensional four-head cross-attention     |
| Foundation models      | Fixed ECG and PPG embeddings (768 and 256 dimensions per window) with separate summary projections   |
| Ankle IMU              | Shared encoder for both ankles, with ECG queries over PPG and both ankle streams                     |
| Clinical context       | TabPFN with 32 estimators, fitted within each training partition                                     |
| Fusion                 | Clinical data and embeddings combined with cross-attention, mean pooling, or no waveform input       |
| Embedding residual     | Compact TCN trained on cross-fitted tabular prediction errors                                        |
| Additional corrections | TabPFN, ridge regression, partial least squares, and body weight adjustments                         |

## Inputs

The label CSV or xlsx requires these columns:

```css
id, gender, age, height, weight, bmi, vo2max, distance, RestSpO2, Rest SBP/DBP, RestHR, RestBorg Dyspnea, RestBorg Fatigue, SportSpO2, Sport SBP/DBP, SportHR, SportBorg Dyspnea, SportBorg Fatigue
```

`gender` must use a consistent 0/1 encoding, 0 means female and 1 means male. Clinical missing values are imputed using the current training partition only. The fold JSON has a `folds` list with `fold`, `train_ids`, and `test_ids` for folds 1-5.

Each participant directory contains:

```bash
crop_ecg_nn_250hz.npy       # 90,000 single-channel samples
crop_ppg_denoised_100hz.npy # 36,000 single-channel samples
ecg_embeddings_tiny.npy    # (36, 768)
ecg_embeddings_base.npy    # (36, 768)
ppg_embeddings.npy     # (36, 256)
gait.npy
hr_trend.npy
gait_info.json
crop_imu1.npy             # 6 channels, 18000 samples, left ankle
crop_imu2.npy             # 6 channels, 18000 samples, right ankle
```

## References

[💓 Cardiac Sensing FM: A Multi-Modal Foundation Model for Cardiac Sensing Biosignals](https://github.com/guxiao0822/Cardiac-Sensing-FM)

[xMAE &#34;Physiology-Aware Masked Cross-Modal Reconstruction for Biosignal Representation Learning&#34;](https://github.com/hzhou3/xMAE)

[Accurate predictions on small data with a tabular foundation model](https://www.nature.com/articles/s41586-024-08328-6)
