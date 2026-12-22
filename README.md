# Leak-Free 1D-CNN Replication: S&P 500 Stock Movement Prediction

Date: 2026-12-22

This project is a leak-free PyTorch replication of Rahul Gupta's paper *S&P 500 Stock's Movement Prediction using CNN* (arXiv preprint 2512.21804). Replacing randomly shuffled overlapping sliding windows with chronological splits and a 30-trading-day safety gap reduced untouched JPMorgan (`JPM`) 30-day (`T+30`) test performance from the paper's headline 91% down to 53.8% overall accuracy (50.1% balanced accuracy).

## Project Summary

- **Model tested:** 8 one-dimensional convolutional layers (kernel width `9`, scaling from `128` to `1,024` channels at `--width-scale 1.0`), ReLU on layer 1, LeakyReLU + BatchNorm + Dropout (`--keep-prob 0.6`) on layers 2-8, adaptive average pooling, and a 2-layer classification head (`2048 -> 256 -> 2`) trained with Adam (`--lr 1e-3`).
- **Input features (10 channels):** Raw split-unadjusted `OPEN`, `HIGH`, `LOW`, `CLOSE`, `VOLUME` paired with dividend- and split-adjusted `ADJ_OPEN`, `ADJ_HIGH`, `ADJ_LOW`, `ADJ_CLOSE`, `ADJ_VOLUME` over 256-day lookback windows.
- **Chronological splits (`jpm_daily.csv`, 5,528 trading days):**
  - Training period: `2005-01-03` to `2020-04-16` (`3,848` trading days, `3,593` windows: `2,202` rising vs. `1,391` falling)
  - Safety gap: `30` trading days skipped between splits
  - Validation period: `2020-06-01` to `2023-09-07` (`824` trading days, `569` windows)
  - Final test period: `2023-10-20` to `2026-11-09` (`766` trading days, `511` windows)
- **Hardware split:** Data fetching, smoke tests, and single-window inference ran on an Ubuntu laptop CPU (AMD Ryzen 3 3200U / Radeon Vega 3 integrated graphics, using `--width-scale 0.125` or `0.25` and `--batch-size 32`), while full-width 100-epoch training (`--width-scale 1.0 --batch-size 250`) ran on a Google Colab NVIDIA Tesla T4 GPU.

## Untouched Test Metrics (`2023-10-20` to `2026-11-09`, `JPM`, `T+30`)

| Experiment | Best pass | Test accuracy | Balanced accuracy | Rising caught | Falling caught | Always-BUY baseline |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Global min-max (`2005-2020`) | Pass 65 | 47.0% | 42.5% | 63.0% | 22.0% | 60.9% |
| Per-window min-max (`0-1`) | Pass 13 | 53.8% | 50.1% | 67.2% | 33.0% | 60.9% |

## Key Findings

- **Overlapping-window leakage inflated the paper's 91% figure:** Adjacent 256-day sliding windows share 255 of 256 trading days. Random shuffling across train, validation, and test leaks near-identical windows between splits; chronological splitting with a 30-day gap removes that leakage.
- **Price-level drift broke global scaling:** Scaling `2025-12-16` to `2026-12-22` (`$307.33` close) with `2005-2020` min/max placed 80.2% of values outside `[0, 1]`. Switching to per-window min-max removed the out-of-range distortion and improved test balanced accuracy from 42.5% to 50.1%.
- **Overfitting and uncalibrated logits:** On the per-window Colab run, training error fell from `0.7483` (pass 1) to `0.2467` (pass 100) while validation balanced accuracy peaked at pass 13 and dropped to 37.1% by pass 100. High softmax scores (such as 97.7% higher vs. 2.3% lower or flat on `2025-12-16` to `2026-12-22`) reflect uncalibrated logits rather than true probability.

## Commands

### 1. Environment Setup (Ubuntu)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install numpy pandas torch yfinance
```

### 2. Fetch Daily Market History

```bash
python3 fetch_stock_csv.py --ticker JPM --start 2005-01-01 --out jpm_daily.csv
```

### 3. Fast Local CPU Smoke Test

```bash
rm -rf outputs_smoke
python3 train_stock_cnn.py \
  --csv jpm_daily.csv \
  --horizon 30 \
  --epochs 1 \
  --batch-size 32 \
  --width-scale 0.125 \
  --out-dir outputs_smoke

python3 -c 'import torch; c = torch.load("outputs_smoke/best_stock_cnn.pt", map_location="cpu", weights_only=True); print("scale_mode:", c.get("scale_mode"))'
```

### 4. Full-Width GPU Training (Google Colab T4)

```bash
python3 train_stock_cnn.py \
  --csv jpm_daily.csv \
  --horizon 30 \
  --epochs 100 \
  --batch-size 250 \
  --width-scale 1.0
```

### 5. Local Plain-English Inference Check

```bash
python3 predict_stock_cnn.py \
  --csv jpm_daily.csv \
  --model outputs/best_stock_cnn.pt \
  --report outputs/summary_report.json
```

### 6. Archive Bundle

```bash
tar -czvf jpm_cnn_archive_2026-12-22.tar.gz \
  README.md \
  fetch_stock_csv.py \
  train_stock_cnn.py \
  predict_stock_cnn.py \
  jpm_daily.csv \
  outputs/best_stock_cnn.pt \
  outputs/summary_report.json
```

## Notes

All outputs from `predict_stock_cnn.py` are experimental model diagnostics, not financial or trading advice.
