#!/usr/bin/env python3
"""Train and evaluate a leak-free 1D-CNN stock movement classifier."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

FEATURE_COLUMNS = [
    "OPEN",
    "HIGH",
    "LOW",
    "CLOSE",
    "VOLUME",
    "ADJ_OPEN",
    "ADJ_HIGH",
    "ADJ_LOW",
    "ADJ_CLOSE",
    "ADJ_VOLUME",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device() -> torch.device:
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"Hardware: Using NVIDIA GPU ({gpu_name}).")
        return torch.device("cuda")
    print("Hardware: No GPU detected. Running on CPU (training will take longer).")
    return torch.device("cpu")


def load_market_csv(csv_path: Path, horizon: int) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Could not find data file at '{csv_path}'. Check the path and try again."
        )

    df = pd.read_csv(csv_path)
    raw_count = len(df)
    if raw_count == 0:
        raise ValueError(f"'{csv_path}' has headers, but 0 rows of data.")

    df.columns = [str(col).strip().upper() for col in df.columns]

    required = ["DATE", *FEATURE_COLUMNS]
    missing = [col for col in required if col not in df.columns]
    if missing:
        missing_list = ", ".join(missing)
        raise ValueError(
            f"Your CSV is missing required columns: {missing_list}."
        )

    df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce", utc=True).dt.tz_localize(None)
    for col in FEATURE_COLUMNS:
        cleaned = (
            df[col]
            .astype(str)
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
            .str.strip()
        )
        df[col] = pd.to_numeric(df[col], errors="coerce")

    bad_counts = {col: int(df[col].isna().sum()) for col in required if df[col].isna().any()}
    df = df.dropna(subset=required).sort_values("DATE").drop_duplicates(subset=["DATE"])
    df = df.reset_index(drop=True)

    dropped = raw_count - len(df)
    if dropped > 0:
        details = ", ".join(f"{col}: {count} unreadable" for col, count in bad_counts.items())
        extra = f" ({details})" if details else ""
        print(f"Data check: Removed {dropped} of {raw_count} rows{extra}.")

    if len(df) <= horizon:
        raise ValueError(
            f"Only {len(df)} valid trading days remained after cleaning, which is not enough "
            f"to look {horizon} trading days ahead. Check your CSV format above."
        )

    future_close = df["ADJ_CLOSE"].shift(-horizon)
    df["TARGET"] = (future_close > df["ADJ_CLOSE"]).astype(np.float32)
    df = df.iloc[:-horizon].copy().reset_index(drop=True)
    df["TARGET"] = df["TARGET"].astype(np.int64)
    return df


def split_with_purge_gap(
    df: pd.DataFrame,
    window: int,
    horizon: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    total = len(df)
    train_end = int(total * train_ratio)
    val_start = train_end + horizon
    val_end = val_start + int(total * val_ratio)
    test_start = val_end + horizon

    train_df = df.iloc[:train_end].reset_index(drop=True)
    val_df = df.iloc[val_start:val_end].reset_index(drop=True)
    test_df = df.iloc[test_start:].reset_index(drop=True)

    for name, part in [("training", train_df), ("validation", val_df), ("test", test_df)]:
        if len(part) < window:
            raise ValueError(
                f"The {name} section only has {len(part)} trading days, "
                f"which is fewer than the {window}-day lookback window. "
                "Use a longer history CSV or lower --window."
            )

    return train_df, val_df, test_df


def fit_minmax(train_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    values = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    mins = values.min(axis=0)
    maxs = values.max(axis=0)
    ranges = np.where((maxs - mins) == 0.0, 1.0, maxs - mins)
    return mins, ranges


def apply_minmax(df: pd.DataFrame, mins: np.ndarray, ranges: np.ndarray) -> np.ndarray:
    values = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    return (values - mins) / ranges


class WindowDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray, window: int = 256):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.window = window

    def __len__(self) -> int:
        return len(self.features) - self.window + 1

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        end = idx + self.window
        x = self.features[idx:end].T
        y = self.labels[end - 1]
        return x, y


class StockConv1D(nn.Module):
    def __init__(
        self,
        in_channels: int = 10,
        kernel_size: int = 9,
        dropout: float = 0.4,
        width_scale: float = 1.0,
    ):
        super().__init__()
        base_widths = [128, 256, 256, 512, 1024, 1024, 1024, 1024]
        scaled = [max(8, int(round(w * width_scale))) for w in base_widths]
        channels = [in_channels, *scaled]
        pad = kernel_size // 2
        layers: list[nn.Module] = []

        for idx in range(8):
            layers.append(
                nn.Conv1d(channels[idx], channels[idx + 1], kernel_size=kernel_size, padding=pad)
            )
            layers.append(nn.BatchNorm1d(channels[idx + 1]))
            layers.append(nn.ReLU() if idx == 0 else nn.LeakyReLU(0.1))
            layers.append(nn.Dropout(dropout))

        self.conv = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(2)
        flat_size = scaled[-1] * 2
        hidden_size = max(32, int(round(256 * width_scale)))
        self.head = nn.Sequential(
            nn.Linear(flat_size, hidden_size),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.pool(self.conv(x)).flatten(1)
        return self.head(features)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            batch_n = y.size(0)
            total_loss += loss.item() * batch_n
            total_examples += batch_n
            all_preds.append(logits.argmax(dim=1).cpu().numpy())
            all_targets.append(y.cpu().numpy())

    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    accuracy = float((preds == targets).mean())

    up_mask = targets == 1
    down_mask = targets == 0
    up_recall = float((preds[up_mask] == 1).mean()) if up_mask.any() else 0.0
    down_recall = float((preds[down_mask] == 0).mean()) if down_mask.any() else 0.0
    balanced_accuracy = 0.5 * (up_recall + down_recall)

    return {
        "loss": total_loss / max(total_examples, 1),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "up_recall": up_recall,
        "down_recall": down_recall,
        "predicted_up_share": float((preds == 1).mean()),
        "actual_up_share": float((targets == 1).mean()),
    }


def format_date_span(part: pd.DataFrame) -> str:
    start = part["DATE"].iloc[0].strftime("%Y-%m-%d")
    end = part["DATE"].iloc[-1].strftime("%Y-%m-%d")
    return f"{start} to {end} ({len(part)} trading days)"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a leak-free 1D-CNN model to forecast stock direction."
    )
    parser.add_argument("--csv", type=Path, required=True, help="Path to daily market CSV file.")
    parser.add_argument("--horizon", type=int, default=30, help="Trading days ahead to predict.")
    parser.add_argument("--window", type=int, default=256, help="Lookback window length in days.")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training passes.")
    parser.add_argument("--batch-size", type=int, default=250, help="Samples per training batch.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument("--keep-prob", type=float, default=0.6, help="Dropout keep probability.")
    parser.add_argument("--width-scale", type=float, default=0.25, help="Channel size multiplier (0.25 is laptop-friendly; 1.0 matches the full paper.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for repeatability.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs"),
        help="Folder where the saved model and summary report will be written.",
    )
    args = parser.parse_args()

    if not (0.0 < args.keep_prob <= 1.0):
        raise ValueError("--keep-prob must be greater than 0 and at most 1.")

    set_seed(args.seed)
    device = choose_device()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading market history from '{args.csv}'...")
    df = load_market_csv(args.csv, horizon=args.horizon)
    train_df, val_df, test_df = split_with_purge_gap(
        df, window=args.window, horizon=args.horizon
    )

    print(f"Training period:   {format_date_span(train_df)}")
    print(f"Safety gap:        {args.horizon} trading days skipped between splits")
    print(f"Validation period: {format_date_span(val_df)}")
    print(f"Final test period: {format_date_span(test_df)}")

    mins, ranges = fit_minmax(train_df)
    train_ds = WindowDataset(
        apply_minmax(train_df, mins, ranges),
        train_df["TARGET"].to_numpy(),
        window=args.window,
    )
    val_ds = WindowDataset(
        apply_minmax(val_df, mins, ranges),
        val_df["TARGET"].to_numpy(),
        window=args.window,
    )
    test_ds = WindowDataset(
        apply_minmax(test_df, mins, ranges),
        test_df["TARGET"].to_numpy(),
        window=args.window,
    )

    print(
        f"Prepared {len(train_ds)} training windows, {len(val_ds)} validation windows, "
        f"and {len(test_ds)} test windows ({args.horizon}-day forecast)."
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    dropout_rate = 1.0 - args.keep_prob
    model = StockConv1D(in_channels=len(FEATURE_COLUMNS), kernel_size=9, dropout=dropout_rate, width_scale=args.width_scale).to(
        device
    )
#    criterion = nn.CrossEntropyLoss()
    train_targets = train_df["TARGET"].to_numpy()[args.window - 1 :]
    up_count = max(int((train_targets == 1).sum()), 1)
    down_count = max(int((train_targets == 0).sum()), 1)
    total_count = up_count + down_count
    class_weights = torch.tensor(
        [total_count / (2.0 * down_count), total_count / (2.0 * up_count)],
        dtype=torch.float32,
        device=device,
    )
    print(
        f"Class balance in training: {up_count} rising windows vs. "
        f"{down_count} falling windows (auto-balanced loss enabled)."
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_balanced = -1.0
    best_epoch = 0
    ckpt_path = args.out_dir / "best_stock_cnn.pt"

    print("Starting training...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * y.size(0)
            seen += y.size(0)

        train_loss = running_loss / max(seen, 1)
        val_stats = evaluate(model, val_loader, criterion, device)

        improved = val_stats["balanced_accuracy"] > best_val_balanced
        if improved:
            best_val_balanced = val_stats["balanced_accuracy"]
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "mins": mins.tolist(),
                    "ranges": ranges.tolist(),
                    "feature_columns": FEATURE_COLUMNS,
                    "window": args.window,
                    "horizon": args.horizon,
                },
                ckpt_path,
            )

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            marker = " (new best validation score)" if improved else ""
            print(
                f"Pass {epoch:>3}/{args.epochs} | "
                f"Training error: {train_loss:.4f} | "
                f"Validation accuracy: {val_stats['accuracy'] * 100:.1f}% | "
                f"Balanced accuracy: {val_stats['balanced_accuracy'] * 100:.1f}%{marker}"
            )

    saved = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    test_stats = evaluate(model, test_loader, criterion, device)

    train_majority = int(round(float(train_df["TARGET"].mean())))
    majority_label = "higher (BUY)" if train_majority == 1 else "lower or flat (SELL)"
    baseline_acc = (
        test_stats["actual_up_share"]
        if train_majority == 1
        else (1.0 - test_stats["actual_up_share"])
    )

    print("\n--- Final Untouched Test Summary ---")
    print(f"Best model came from pass {best_epoch}.")
    print(f"Overall accuracy on unseen dates:  {test_stats['accuracy'] * 100:.1f}%")
    print(f"Balanced accuracy (up vs. down):   {test_stats['balanced_accuracy'] * 100:.1f}%")
    print(f"Correctly caught rising periods:   {test_stats['up_recall'] * 100:.1f}%")
    print(f"Correctly caught falling periods:  {test_stats['down_recall'] * 100:.1f}%")
    print(
        f"Simple baseline (always guess {majority_label}): {baseline_acc * 100:.1f}%"
    )
    print(f"Saved model file:   {ckpt_path}")

    report_path = args.out_dir / "summary_report.json"
    report = {
        "best_epoch": best_epoch,
        "horizon_days": args.horizon,
        "window_days": args.window,
        "test_metrics": test_stats,
        "majority_baseline_label": majority_label,
        "majority_baseline_accuracy": baseline_acc,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved plain report: {report_path}")


if __name__ == "__main__":
    main()
