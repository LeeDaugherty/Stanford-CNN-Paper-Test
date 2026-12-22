#!/usr/bin/env python3
"""Download daily stock history and save the 10 raw + adjusted columns."""

import argparse
from pathlib import Path
import pandas as pd
import yfinance as yf


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch daily stock CSV for train_stock_cnn.py.")
    parser.add_argument("--ticker", default="JPM", help="Stock symbol (default: JPM).")
    parser.add_argument("--start", default="2005-01-01", help="Start date YYYY-MM-DD.")
    parser.add_argument("--out", type=Path, default=Path("jpm_daily.csv"), help="Output CSV path.")
    args = parser.parse_args()

    print(f"Downloading daily history for {args.ticker} starting {args.start}...")
    raw = yf.download(
        args.ticker,
        start=args.start,
        auto_adjust=False,
        actions=True,
        progress=False,
    )
    if raw.empty:
        raise RuntimeError(f"No data returned for '{args.ticker}'. Check the symbol and network.")

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    raw = raw.reset_index()
    ratio = raw["Adj Close"] / raw["Close"]

    out_df = pd.DataFrame(
        {
            "DATE": pd.to_datetime(raw["Date"]).dt.strftime("%Y-%m-%d"),
            "OPEN": raw["Open"],
            "HIGH": raw["High"],
            "LOW": raw["Low"],
            "CLOSE": raw["Close"],
            "VOLUME": raw["Volume"],
            "ADJ_OPEN": raw["Open"] * ratio,
            "ADJ_HIGH": raw["High"] * ratio,
            "ADJ_LOW": raw["Low"] * ratio,
            "ADJ_CLOSE": raw["Adj Close"],
            "ADJ_VOLUME": raw["Volume"] / ratio.replace(0, pd.NA),
        }
    ).dropna()

    out_df.to_csv(args.out, index=False)
    print(f"Saved {len(out_df)} trading days to '{args.out}'.")


if __name__ == "__main__":
    main()

