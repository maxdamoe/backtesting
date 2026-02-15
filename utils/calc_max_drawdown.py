"""
Calculate max drawdown from grid_test_4h_trades_best.csv.
Assumes trades are applied in exit_time order; starting portfolio = 100k.
"""

import pandas as pd
from pathlib import Path

STARTING_CAPITAL = 100_000
TRADES_CSV = Path(__file__).resolve().parent / "grid_test_4h_trades_best.csv"
DD_THRESHOLD_DOL = 20_000  # Print dates for all drawdowns exceeding this amount


def main():
    if not TRADES_CSV.exists():
        print(f"File not found: {TRADES_CSV}")
        return

    df = pd.read_csv(TRADES_CSV)
    if "net_pnl" not in df.columns:
        print("CSV must have 'net_pnl' column")
        return

    # Sort by exit time so we apply PnL in chronological order
    if "exit_time" in df.columns:
        df["exit_time"] = pd.to_datetime(df["exit_time"])
        df = df.sort_values("exit_time").reset_index(drop=True)

    # Equity curve: start at STARTING_CAPITAL, add each trade's net_pnl
    equity = STARTING_CAPITAL + df["net_pnl"].cumsum()
    equity = pd.concat([pd.Series([STARTING_CAPITAL]), equity]).reset_index(drop=True)

    # Running peak (max equity seen so far)
    peak = equity.cummax()
    # Drawdown at each step ($)
    drawdown_dol = peak - equity
    # Drawdown as % of peak
    drawdown_pct = (drawdown_dol / peak * 100).replace([float("inf"), -float("inf")], float("nan"))

    max_dd_dol = drawdown_dol.max()
    max_dd_pct = drawdown_pct.max()
    # Index where max drawdown occurred (first occurrence) - this is the trough
    idx_trough = drawdown_dol.idxmax()
    peak_before = peak.iloc[idx_trough] if idx_trough < len(peak) else None
    trough = equity.iloc[idx_trough] if idx_trough < len(equity) else None

    # Find the peak index (last time equity equaled the peak before the trough)
    peak_val = peak.iloc[idx_trough]
    eq_peak = equity.iloc[: idx_trough + 1] == peak_val
    peak_idx = eq_peak[eq_peak].index[-1] if eq_peak.any() else 0
    # Trades that caused the drawdown: from peak_idx (inclusive) to idx_trough (exclusive)
    # equity[peak_idx] = state after trades 0..peak_idx-1; equity[idx_trough] = after trades 0..idx_trough-1
    # So the drawdown came from trades at indices peak_idx .. idx_trough-1
    trade_start = int(peak_idx)
    trade_end = int(idx_trough)
    dd_trades = df.iloc[trade_start:trade_end] if trade_end > trade_start else pd.DataFrame()

    # Find all drawdown periods exceeding DD_THRESHOLD_DOL
    # Peaks: indices where equity equals running max; trough = min between consecutive peaks
    peak_indices = (equity == peak).values
    peak_idxs = [i for i in range(len(equity)) if peak_indices[i]]
    large_drawdowns: list[dict] = []
    for j in range(len(peak_idxs)):
        p_start = peak_idxs[j]
        p_end = peak_idxs[j + 1] if j + 1 < len(peak_idxs) else len(equity)
        segment = equity.iloc[p_start:p_end]
        if len(segment) < 2:
            continue
        trough_idx = segment.idxmin()
        dd_dol = equity.iloc[p_start] - equity.iloc[trough_idx]
        if dd_dol >= DD_THRESHOLD_DOL:
            t_start = int(p_start)
            t_end = int(trough_idx)
            dd_trades_sub = df.iloc[t_start:t_end] if t_end > t_start else pd.DataFrame()
            large_drawdowns.append({
                "dd_dol": dd_dol,
                "peak_equity": equity.iloc[p_start],
                "trough_equity": equity.iloc[trough_idx],
                "trades": dd_trades_sub,
            })

    # Max drawdown from start: how far below starting capital we ever went (over whole series)
    min_equity_overall = equity.min()
    max_dd_from_start_dol = max(0.0, STARTING_CAPITAL - min_equity_overall)
    max_dd_from_start_pct = (max_dd_from_start_dol / STARTING_CAPITAL * 100) if STARTING_CAPITAL else 0.0

    # Max drawdown from start *before turning profitable*: worst drawdown before first time back above 100k
    underwater = equity < STARTING_CAPITAL
    first_underwater = underwater.idxmax() if underwater.any() else None
    if first_underwater is not None:
        # From first time we go below 100k, find first time we get back to >= 100k
        after_underwater = equity.iloc[first_underwater:]
        back_above = after_underwater >= STARTING_CAPITAL
        first_back_above_idx = back_above.idxmax() if back_above.any() else None
        if first_back_above_idx is not None:
            period = equity.iloc[first_underwater : first_back_above_idx + 1]
        else:
            period = equity.iloc[first_underwater:]
        min_equity_before_profitable = period.min()
        max_dd_from_start_before_profitable_dol = STARTING_CAPITAL - min_equity_before_profitable
        max_dd_from_start_before_profitable_pct = (max_dd_from_start_before_profitable_dol / STARTING_CAPITAL * 100)
    else:
        max_dd_from_start_before_profitable_dol = 0.0
        max_dd_from_start_before_profitable_pct = 0.0

    print(f"Trades file: {TRADES_CSV}")
    print(f"Starting capital: ${STARTING_CAPITAL:,.2f}")
    print(f"Number of trades: {len(df)}")
    print(f"Final equity:     ${equity.iloc[-1]:,.2f}")
    print(f"Total net PnL:    ${equity.iloc[-1] - STARTING_CAPITAL:,.2f}")
    print()
    print("--- Max drawdown (peak-to-trough) ---")
    print(f"Max drawdown ($): ${max_dd_dol:,.2f}")
    print(f"Max drawdown (%): {max_dd_pct:.2f}%")
    if peak_before is not None and trough is not None:
        print(f"  (Peak ${peak_before:,.2f} → Trough ${trough:,.2f})")
    if len(dd_trades) > 0 and "entry_time" in dd_trades.columns:
        print(f"  Trades in drawdown ({len(dd_trades)}), by entry start:")
        for t in sorted(dd_trades["entry_time"]):
            print(f"    {t}")
    print()
    print(f"--- All drawdowns > ${DD_THRESHOLD_DOL:,} ---")
    for i, dd in enumerate(large_drawdowns, 1):
        print(f"  Drawdown #{i}: ${dd['dd_dol']:,.2f} (Peak ${dd['peak_equity']:,.2f} → Trough ${dd['trough_equity']:,.2f})")
        if len(dd["trades"]) > 0 and "entry_time" in dd["trades"].columns:
            print(f"    Trades ({len(dd['trades'])}), by entry start:")
            for t in sorted(dd["trades"]["entry_time"]):
                print(f"      {t}")
    if not large_drawdowns:
        print("  (none)")
    print()
    print("--- Max drawdown from start (vs starting capital) ---")
    print(f"Max drawdown from start ($): ${max_dd_from_start_dol:,.2f}")
    print(f"Max drawdown from start (%): {max_dd_from_start_pct:.2f}%")
    print(f"  (Lowest equity: ${min_equity_overall:,.2f})")
    print()
    print("--- Max drawdown from start before turning profitable ---")
    print(f"  (Worst drawdown before first time back above ${STARTING_CAPITAL:,.0f})")
    print(f"Max drawdown from start before profitable ($): ${max_dd_from_start_before_profitable_dol:,.2f}")
    print(f"Max drawdown from start before profitable (%): {max_dd_from_start_before_profitable_pct:.2f}%")


if __name__ == "__main__":
    main()
