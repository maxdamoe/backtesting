#!/usr/bin/env python3
"""
Calculate loss streaks from a trades CSV.

Reads trade data and computes:
- Max loss streak (longest run of consecutive losing trades)
- Distribution of loss streak lengths
- When each loss streak occurred
- Cumulative loss during each streak
- PnL breakdown by direction (longs vs shorts)

Usage:
  python calc_loss_streaks.py [trades.csv]
  Default: grid_test_4h_trades_best.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd


def calc_loss_streaks(df: pd.DataFrame, pnl_col: str = "net_pnl") -> dict:
    """Compute loss streaks from trade data. Trades must be sorted by entry_time."""
    if pnl_col not in df.columns:
        raise ValueError(f"Column '{pnl_col}' not found. Available: {list(df.columns)}")

    is_loss = df[pnl_col] <= 0
    streaks: list[dict] = []
    current_streak: list[int] = []
    current_loss_sum = 0.0

    for i in range(len(df)):
        if is_loss.iloc[i]:
            current_streak.append(i)
            current_loss_sum += df[pnl_col].iloc[i]
        else:
            if current_streak:
                streaks.append({
                    "length": len(current_streak),
                    "total_loss": current_loss_sum,
                    "start_entry": df["entry_time"].iloc[current_streak[0]],
                    "end_exit": df["exit_time"].iloc[current_streak[-1]],
                    "indices": current_streak.copy(),
                })
                current_streak = []
                current_loss_sum = 0.0

    if current_streak:
        streaks.append({
            "length": len(current_streak),
            "total_loss": current_loss_sum,
            "start_entry": df["entry_time"].iloc[current_streak[0]],
            "end_exit": df["exit_time"].iloc[current_streak[-1]],
            "indices": current_streak.copy(),
        })

    # Distribution: count of streaks by length
    if not streaks:
        dist = {}
    else:
        lengths = [s["length"] for s in streaks]
        dist = pd.Series(lengths).value_counts().sort_index().to_dict()

    return {
        "streaks": streaks,
        "max_streak": max((s["length"] for s in streaks), default=0),
        "n_streaks": len(streaks),
        "distribution": dist,
        "total_trades": len(df),
        "total_losses": sum(1 for x in is_loss if x),
    }


def main():
    parser = argparse.ArgumentParser(description="Calculate loss streaks from trades CSV")
    parser.add_argument(
        "file",
        nargs="?",
        default=Path(__file__).parent / "grid_test_4h_trades_best.csv",
        help="Path to trades CSV (default: grid_test_4h_trades_best.csv)",
    )
    parser.add_argument(
        "--pnl-col",
        default="net_pnl",
        help="Column name for PnL (default: net_pnl)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print each loss streak with dates",
    )
    args = parser.parse_args()

    path = Path(args.file)
    if not path.exists():
        print(f"Error: File not found: {path}", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(path)
    if "entry_time" not in df.columns:
        print("Error: CSV must have 'entry_time' column for ordering.", file=sys.stderr)
        sys.exit(1)

    df["entry_time"] = pd.to_datetime(df["entry_time"])
    df["exit_time"] = pd.to_datetime(df["exit_time"])
    df = df.sort_values("entry_time").reset_index(drop=True)

    result = calc_loss_streaks(df, pnl_col=args.pnl_col)

    pnl_col = args.pnl_col
    pnl_long = pnl_short = n_long = n_short = None
    if "direction" in df.columns and pnl_col in df.columns:
        longs = df["direction"].str.lower().isin(("long", "l"))
        shorts = df["direction"].str.lower().isin(("short", "s"))
        pnl_long = df.loc[longs, pnl_col].sum()
        pnl_short = df.loc[shorts, pnl_col].sum()
        n_long = longs.sum()
        n_short = shorts.sum()

    print(f"File: {path.name}")
    print(f"Total trades: {result['total_trades']}")
    print(f"Total losses: {result['total_losses']}")
    print(f"Loss streaks: {result['n_streaks']}")
    print(f"Max loss streak: {result['max_streak']} consecutive losses")
    print()
    print("Loss streak distribution (length -> count):")
    for length, count in sorted(result["distribution"].items()):
        print(f"  {length}: {count}")

    if pnl_long is not None and pnl_short is not None:
        print()
        print("PnL by direction:")
        print(f"  Longs:  ${pnl_long:,.2f}  ({n_long} trades)")
        print(f"  Shorts: ${pnl_short:,.2f}  ({n_short} trades)")
        print(f"  Total:  ${pnl_long + pnl_short:,.2f}")

    if args.verbose and result["streaks"]:
        print()
        print("Loss streaks:")
        for i, s in enumerate(result["streaks"], 1):
            print(f"  #{i}  Length {s['length']}  "
                  f"Total loss: ${s['total_loss']:,.2f}  "
                  f"{s['start_entry']} -> {s['end_exit']}")


if __name__ == "__main__":
    main()
