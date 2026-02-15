"""
Simple 4h SMA crossover grid test.

Resamples 1m data to 4h for crossover detection. Crossovers occur only at 4h
boundaries. Entry at the close of the 4h candle that just locked in the crossover (i.e. the close of the last 1m bar of that 4h period).

Exit logic: Chandelier (ATR-based) + optional SL off fast SMA + optional hard SL off entry.
- Hard SL off entry: long exits if close <= entry*(1-pct); short if close >= entry*(1+pct). None = off.
- Chandelier: trail by ATR. Long exits when close <= high - (mult * ATR); short when close >= low + (mult * ATR).
- SL off fast SMA (grid): long exits if close <= fast_sma*(1-pct); short if close >= fast_sma*(1+pct). None = off.
- BE activation rule: once unrealized profit >= trigger_dol, move stop to lock_in_dol profit (exit if price would imply profit <= lock_in_dol). None = off.
- Hard stop loss (HARD_STOP_LOSS_PCT): always exit if drawdown reaches this % (e.g. 6%). None = off.

Uses 1-minute candles for entries and exits, but calculates 4h SMAs and crossovers using normal 4-hour time frames.

"""

import ast
import os
import random
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict
from itertools import product
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from tqdm import tqdm

############################################
# CONFIG
############################################

_root_dir = Path(__file__).resolve().parent
# 1m data: use btc_1m_binance_perps.parquet in this repo, or fetch_data sibling layout
DATA_PATH = _root_dir / "btc_1m_binance_perps.parquet"
if not DATA_PATH.exists():
    DATA_PATH = _root_dir.parent / "fetch_data" / "data" / "BTCUSDT" / "1m.parquet"

# Bar period for crossover. Single value or grid.
BAR_HOURS = 4.0  # Used when BAR_HOURS_RANGE is None
BAR_HOURS_RANGE = None  # Grid: e.g. [3.5, 3.75, 4.0, 4.25]. Use [4.0] for single value.

# SMA periods in bars (computed on resampled data at BAR_HOURS)
# Fast must be < slow for crossovers to make sense
FAST_SMA_RANGE = [27, 28, 29, 30, 31]
SLOW_SMA_RANGE = [27, 28, 29, 30, 31]
# Exponential moving average (EMA) periods in 4h bars
#FAST_EMA_RANGE = [5, 10, 15, 20]
#SLOW_EMA_RANGE = [15, 20, 25, 30, 35, 40]

STARTING_CAPITAL = 100000  # Starting portfolio value
LEVERAGE = 2.0  # Leverage multiplier (e.g., 2.0 = 2x)
TRADE_NOTIONAL = 100000  # Used when USE_COMPOUNDING = False (fixed notional per trade)
TAKER_FEE = 0.00045
MAKER_FEE = 0.00015

# --- BEHAVIOR TOGGLES ---
USE_COMPOUNDING = False   # True: use (portfolio/2)*leverage per trade; False: fixed TRADE_NOTIONAL per trade
MAX_TWO_OPEN_TRADES = False  # True: max 1 long + 1 short at a time; False: trade at every crossover (multiple positions per direction)
MAX_OPEN_POSITIONS = 2  # Max total open trades at once. None = no limit.
# When True: only ever 1 trade; on crossover close it and open the new direction (e.g. long + bearish cross → close long at close, open short).
FLIP_ON_CROSSOVER = False

# Chandelier exit: trail by % below high / above low (used when CHANDELIER_EXIT = True)
CHANDELIER_EXIT = True
# Grid: trail % (e.g. 0.10 = 10% below high / above low)
CHANDELIER_PCT_RANGE = [0.04, 0.055, 0.065, 0.07, 0.08, 0.09, 0.1]



# Range-position-adjusted Chandelier for shorts: trail tighter when price high in range, looser when low
# None = use normal Chandelier. Value = multiplier. Uses squared deviation so extremes (0, 100) get stronger effect, middle (~50) stays near 1.0
# deviation = (range_position_pct - 50) / 50; factor = 1 - mult * 0.5 * sign(deviation) * deviation²; effective_sl_pct = sl_pct * clip(factor, 0.5, 1.5)
CHANDELIER_RANGE_POSITION_MULTIPLIER_RANGE_SHORTS = [None]  # None = normal Chandelier for shorts

# Independent Chandelier adjusters for shorts (regression: P=3.57e-10 for RSI). Bad = tighten when high.
# Formula: short_sl_pct = base * (1 + additive). RSI: high RSI = worse PnL for shorts → tighten.
CHANDELIER_RSI_MULT_SHORTS = [None]   # bad: P=3.57e-10, coef -328 → high RSI → tighten

# Range-position-adjusted Chandelier for longs (regression: high at_exit_range_position_pct → worse PnL). Tighten trail when price high in range.
# None = no adjustment. Value = multiplier; same squared-deviation formula, then effective_trail_pct = base_trail_pct * clip(1/factor, 0.67, 2.0)
CHANDELIER_RANGE_POSITION_MULTIPLIER_RANGE_LONGS = [None]

# Independent Chandelier adjusters for longs (each acts like ADX). Top 3–4 from regression: stat sig + large coef.
# Formula: adjusted_trail_pct = sl_pct * (1 + bad_terms - good_terms). ADX at close is gridded separately.
# Mult scale: ~0.15–0.25 on normalized [0,1] = up to 15–25% change in trail (strong signals get larger mult).
CHANDELIER_VOL_RATIO_MULT_LONGS = [None]   # bad: high vol → tighten (light→strong)
CHANDELIER_DIST_SLOW_MULT_LONGS = [None]   # bad: far from slow → tighten
CHANDELIER_DIST_FAST_MULT_LONGS = [None]   # good: above fast → stay wide (capped to avoid over-widen)
CHANDELIER_CROSSOVER_MULT_LONGS = [None]   # good: strong crossover → stay wide         # good: P=0.0023, coef +82.7k → strong crossover → stay wide
CHANDELIER_ATR_MULT_LONGS = [None]                           # weaker coef (~3.5k); excluded from grid
CHANDELIER_ADX_MULTIPLIER_RANGE_LONGS = [None,]  # None = normal Chandelier

# SL off fast SMA: exit long when close <= fast_sma * (1 - pct); exit short when close >= fast_sma * (1 + pct)
# None = disable this exit
SL_PCT_OFF_FAST_SMA_RANGE = [None]

# Hard SL off entry: exit long when close <= entry * (1 - pct); exit short when close >= entry * (1 + pct)
# None = disable this exit
SL_PCT_OFF_ENTRY_RANGE = [None]

# Hard stop loss (always on when set): exit any trade if drawdown reaches this %. Long: close <= entry*(1-pct); short: close >= entry*(1+pct).
# Prevents large losses; checked every bar. None = off.
HARD_STOP_LOSS_PCT = 0.06

# Hard take-profit (dollar): exit when unrealized profit reaches this amount; exit at price that locks in exactly this profit. None = off.
HARD_TAKE_PROFIT_DOL = 18000

# Breakeven after X%: once unrealized profit reaches trigger, move effective stop to entry (no loss)
# None = disable. e.g. 0.01 = activate breakeven after +1% move in our favor
BREAKEVEN_TRIGGER_PCT_RANGE = [None]

# Profit lock-in tiers (dollar-based): list of (trigger_dol, lock_in_dol). At each trigger, move stop to lock in that amount.
# 5k→1k, 6k→2k, 7k→3k, 8k→4k, 9k→5k, 10k→6k.
BE_ACTIVATION_RULE_DOL_RANGE = [[
    (5000, 1000), (6000, 3000), (7000, 4000), (8000, 5000), (9000, 6000), (10000, 7000),
]]

# Long entry filter from regression (BTC longs: higher 4h bar return at entry → worse PnL). Skip long when bar that locked in crossover is "super green".
# None = no filter. Grid: test multiple thresholds (e.g. 2.0 = don't enter long when at_entry_bar_return_4h_pct > 2%)
LONG_ENTRY_MAX_BAR_RETURN_4H_PCT_RANGE = [None]

# Entry price distance from fast SMA: require price to be at least X% away from fast SMA before entering
# None = no filter. For longs: price must be >= fast_sma * (1 + pct). For shorts: price must be <= fast_sma * (1 - pct)
ENTRY_PRICE_DIST_FROM_FAST_SMA_PCT_RANGE = [None]

# ONE_PER_DIRECTION: set from MAX_TWO_OPEN_TRADES (True = max 1 long + 1 short; False = trade every crossover)
ONE_PER_DIRECTION = MAX_TWO_OPEN_TRADES

# Crossover cooldown: after any crossover, skip new entries (long or short) for X minutes.
# None = no cooldown.
CROSSOVER_COOLDOWN_MINUTES_RANGE = [None]

# Lookbacks for range_position_pct and atr_ratio (used when CHANDELIER_RANGE_POSITION_MULTIPLIER_RANGE_SHORTS has non-None)
_RANGE_LOOKBACK_1M = 20
_ATR_PERIOD_1M = 14
_ATR_MEDIAN_LOOKBACK_1M = 50

# Volatility ratio for balancing beam: short-term / long-term vol of 1m returns
_VOL_SHORT_1M = 20
_VOL_LONG_1M = 100

# Date range to pull candles (None = no limit)
START_DATE = "2023-01-01"
END_DATE = "2025-08-01"

# Parallelization (None = auto-detect CPUs)
USE_MULTIPROCESSING = True
MAX_WORKERS = None  # None = os.cpu_count() - 1

# Limit number of combos to test; None = test all. If set, that many combos are randomly sampled.
MAX_COMBOS_TO_TEST = None  # None = run full grid; e.g. 1000 for a random subset
RANDOM_SEED = 42  # Set to an int (e.g. 42) for reproducible random sampling

############################################
# HELPERS
############################################


def find_bullish_crossovers(close: pd.Series, fast_period: int, slow_period: int) -> pd.Series:
    """Fast SMA crosses above slow SMA."""
    fast_sma = close.rolling(window=fast_period).mean()
    slow_sma = close.rolling(window=slow_period).mean()
    prev_below = fast_sma.shift(1) <= slow_sma.shift(1)
    curr_above = fast_sma > slow_sma
    return (prev_below & curr_above).fillna(False)


def find_bearish_crossovers(close: pd.Series, fast_period: int, slow_period: int) -> pd.Series:
    """Fast SMA crosses below slow SMA."""
    fast_sma = close.rolling(window=fast_period).mean()
    slow_sma = close.rolling(window=slow_period).mean()
    prev_above = fast_sma.shift(1) >= slow_sma.shift(1)
    curr_below = fast_sma < slow_sma
    return (prev_above & curr_below).fillna(False)


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI (Relative Strength Index), 0-100 scale."""
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).replace([np.inf, -np.inf], np.nan)


def _compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """ADX (Average Directional Index) for trend strength."""
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    up_move = high - prev_high
    down_move = prev_low - low
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean().replace(0, np.nan)
    plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
    minus_di = 100 * (minus_dm.rolling(period).mean() / atr)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    return dx.rolling(window=period).mean()


class _ArraySeries:
    """Thin wrapper so arrays can be passed where Series expected (.values, .index)."""

    def __init__(self, arr: np.ndarray, index):
        self._arr = arr
        self._index = index

    @property
    def values(self):
        return self._arr

    @property
    def index(self):
        return self._index


def _precomputed_to_arrays(pc: dict) -> dict:
    """Convert precomputed (pandas) to arrays-only dict. Reduces pickle size for multiprocessing."""
    idx = pc["close"].index
    out = {
        "close": _ArraySeries(np.asarray(pc["close"].values, dtype=np.float64), idx),
        "open": _ArraySeries(np.asarray(pc["open"].values, dtype=np.float64), idx),
        "high": _ArraySeries(np.asarray(pc["high"].values, dtype=np.float64), idx),
        "low": _ArraySeries(np.asarray(pc["low"].values, dtype=np.float64), idx),
        "slow_sma": _ArraySeries(np.asarray(pc["slow_sma"].values, dtype=np.float64), idx),
        "fast_sma": _ArraySeries(np.asarray(pc["fast_sma"].values, dtype=np.float64), idx) if pc.get("fast_sma") is not None else None,
        "adx": _ArraySeries(np.asarray(pc["adx"].values, dtype=np.float64), idx) if pc.get("adx") is not None else None,
        "entry_bullish_arr": pc.get("entry_bullish_arr"),
        "entry_bearish_arr": pc.get("entry_bearish_arr"),
    }
    for k in ("range_position_pct", "atr_ratio", "bar_return_4h_pct", "dist_from_fast_sma_4h_pct", "dist_from_slow_sma_4h_pct", "crossover_strength_pct", "volatility_ratio", "rsi_4h"):
        s = pc.get(k)
        out[k] = _ArraySeries(np.asarray(s.values, dtype=np.float64), idx) if s is not None else None
    return out


def _bar_resample_freq(bar_hours: float | None = None) -> str:
    """Pandas resample frequency (e.g. 4.0 -> '240min', 3.5 -> '210min'). Uses bar_hours or BAR_HOURS."""
    h = bar_hours if bar_hours is not None else BAR_HOURS
    minutes = int(round(h * 60))
    return f"{minutes}min"


def resample_to_4h(df_1m: pd.DataFrame, bar_hours: float | None = None) -> pd.DataFrame:
    """Resample 1m OHLCV to bar period. Index = bar end time (label='right')."""
    df = df_1m.set_index("open_time").sort_index()
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in df.columns:
        agg["volume"] = "sum"
    return df.resample(_bar_resample_freq(bar_hours), label="right", closed="right").agg(agg).dropna(how="all")


def _precompute_sma_data(df_1m: pd.DataFrame, fast_4h: int, slow_4h: int) -> dict:
    """Precompute 4h SMAs and crossovers; expand to 1m; entry at close of 4h bar that locks in crossover.
    For grid runs, use _precompute_sma_data_from_4h with shared resampled 4h and ADX to avoid redundant work."""
    df_1m = df_1m.set_index("open_time").sort_index()
    df_4h = resample_to_4h(df_1m.reset_index())
    close_4h = df_4h["close"]
    open_4h = df_4h["open"]
    adx_1m = _compute_adx(df_1m["high"], df_1m["low"], df_1m["close"], period=14)
    return _precompute_sma_data_from_4h(df_1m, close_4h, open_4h, adx_1m, fast_4h, slow_4h)


def _needs_optional_indicators() -> bool:
    """True if any Chandelier adjuster or long entry filter uses optional indicators."""
    ranges = [
        CHANDELIER_RANGE_POSITION_MULTIPLIER_RANGE_SHORTS,
        CHANDELIER_RANGE_POSITION_MULTIPLIER_RANGE_LONGS,
        CHANDELIER_VOL_RATIO_MULT_LONGS,
        CHANDELIER_DIST_SLOW_MULT_LONGS,
        CHANDELIER_DIST_FAST_MULT_LONGS,
        CHANDELIER_CROSSOVER_MULT_LONGS,
        CHANDELIER_RSI_MULT_SHORTS,
        LONG_ENTRY_MAX_BAR_RETURN_4H_PCT_RANGE,
    ]
    return any(x is not None for r in ranges for x in r)


def _precompute_sma_data_from_4h(
    df_1m_indexed: pd.DataFrame,
    close_4h: pd.Series,
    open_4h: pd.Series,
    adx_1m: pd.Series,
    fast_4h: int,
    slow_4h: int,
) -> dict:
    """Precompute SMA/crossovers for one (fast, slow) pair using already-resampled 4h and precomputed ADX.
    df_1m_indexed must have open_time as index. open_4h from same resample as close_4h (for bar_return_4h)."""
    close_1m = df_1m_indexed["close"]
    close_1m_index = close_1m.index
    needs_opt = _needs_optional_indicators()

    bar_return_4h_1m = None
    if needs_opt and any(x is not None for x in LONG_ENTRY_MAX_BAR_RETURN_4H_PCT_RANGE):
        bar_return_4h = (close_4h - open_4h) / open_4h.replace(0, np.nan) * 100
        bar_return_4h_1m = bar_return_4h.reindex(close_1m_index).ffill()

    fast_sma_4h = close_4h.rolling(window=fast_4h).mean()
    slow_sma_4h = close_4h.rolling(window=slow_4h).mean()
    bullish_4h = find_bullish_crossovers(close_4h, fast_4h, slow_4h)
    bearish_4h = find_bearish_crossovers(close_4h, fast_4h, slow_4h)

    entry_bullish_set = set()
    entry_bearish_set = set()
    bullish_4h_times = bullish_4h.index[bullish_4h]
    bearish_4h_times = bearish_4h.index[bearish_4h]

    for t_4h in bullish_4h_times:
        slow_val = slow_sma_4h.loc[t_4h]
        if pd.notna(slow_val) and slow_val > 0:
            idx = close_1m_index.searchsorted(t_4h, side="right")
            if idx > 0:
                entry_bullish_set.add(close_1m_index[idx - 1])
    for t_4h in bearish_4h_times:
        slow_val = slow_sma_4h.loc[t_4h]
        if pd.notna(slow_val) and slow_val > 0:
            idx = close_1m_index.searchsorted(t_4h, side="right")
            if idx > 0:
                entry_bearish_set.add(close_1m_index[idx - 1])

    slow_sma_1m = slow_sma_4h.reindex(close_1m_index).ffill()
    fast_sma_1m = fast_sma_4h.reindex(close_1m_index).ffill()

    # Bool arrays for O(1) entry lookup in backtest loop (avoids set lookup per bar)
    entry_bullish_arr = np.asarray(close_1m_index.isin(entry_bullish_set))
    entry_bearish_arr = np.asarray(close_1m_index.isin(entry_bearish_set))

    # Optional indicators: skip when all Chandelier adjusters and long filters are [None] to save memory
    range_position_pct = atr_ratio = dist_from_fast_sma_4h_pct = dist_from_slow_sma_4h_pct = None
    crossover_strength_pct = volatility_ratio = rsi_4h_1m = None
    if needs_opt:
        high_1m = df_1m_indexed["high"].astype(float)
        low_1m = df_1m_indexed["low"].astype(float)
        close_1m_f = close_1m.astype(float)
        high_20 = high_1m.rolling(window=_RANGE_LOOKBACK_1M).max()
        low_20 = low_1m.rolling(window=_RANGE_LOOKBACK_1M).min()
        range_20 = (high_20 - low_20).replace(0, np.nan)
        range_position_pct = (close_1m_f - low_20) / range_20 * 100
        prev_close = close_1m_f.shift(1)
        _chunk = 150_000
        n = len(close_1m_index)
        tr_arr = np.empty(n, dtype=np.float64)
        for start in range(0, n, _chunk):
            end = min(start + _chunk, n)
            hl = (high_1m.iloc[start:end] - low_1m.iloc[start:end]).values
            pc = prev_close.iloc[start:end].values
            hc = np.abs(high_1m.iloc[start:end].values - pc)
            lc = np.abs(low_1m.iloc[start:end].values - pc)
            tr_arr[start:end] = np.maximum(hl, np.maximum(hc, lc))
        tr_1m = pd.Series(tr_arr, index=close_1m_index)
        atr_1m = tr_1m.rolling(window=_ATR_PERIOD_1M).mean()
        atr_median = atr_1m.rolling(window=_ATR_MEDIAN_LOOKBACK_1M).median().replace(0, np.nan)
        atr_ratio = (atr_1m / atr_median).replace([np.inf, -np.inf], np.nan)
        slow_safe = slow_sma_1m.replace(0, np.nan)
        fast_safe = fast_sma_1m.replace(0, np.nan)
        dist_from_fast_sma_4h_pct = (close_1m_f - fast_sma_1m) / fast_safe * 100
        dist_from_slow_sma_4h_pct = (close_1m_f - slow_sma_1m) / slow_safe * 100
        crossover_strength_pct = (fast_sma_1m - slow_sma_1m) / slow_safe * 100
        returns_1m = close_1m_f.pct_change()
        vol_short = returns_1m.rolling(window=_VOL_SHORT_1M).std() * 100
        vol_long = returns_1m.rolling(window=_VOL_LONG_1M).std().replace(0, np.nan) * 100
        volatility_ratio = (vol_short / vol_long).replace([np.inf, -np.inf], np.nan)
        rsi_4h = _compute_rsi(close_4h, period=14)
        rsi_4h_1m = rsi_4h.reindex(close_1m_index).ffill()

    out = {
        "close": close_1m,
        "open": df_1m_indexed["open"],
        "slow_sma": slow_sma_1m,
        "fast_sma": fast_sma_1m,
        "high": df_1m_indexed["high"],
        "low": df_1m_indexed["low"],
        "adx": adx_1m,
        "entry_bullish": entry_bullish_set,
        "entry_bearish": entry_bearish_set,
        "entry_bullish_arr": entry_bullish_arr,
        "entry_bearish_arr": entry_bearish_arr,
    }
    out["range_position_pct"] = range_position_pct
    out["atr_ratio"] = atr_ratio
    out["bar_return_4h_pct"] = bar_return_4h_1m
    out["dist_from_fast_sma_4h_pct"] = dist_from_fast_sma_4h_pct
    out["dist_from_slow_sma_4h_pct"] = dist_from_slow_sma_4h_pct
    out["crossover_strength_pct"] = crossover_strength_pct
    out["volatility_ratio"] = volatility_ratio
    out["rsi_4h"] = rsi_4h_1m
    return out


def run_backtest(
    df_1m: pd.DataFrame,
    fast_4h: int,
    slow_4h: int,
    sl_pct: float = 0.10,
    tp_pct: float = 0.10,
    sl_pct_off_fast_sma: float | None = None,
    sl_pct_off_entry: float | None = None,
    breakeven_trigger_pct: float | None = None,
    chandelier_adx_multiplier_longs: float | None = None,
    chandelier_range_position_multiplier_shorts: float | None = None,
    chandelier_range_position_multiplier_longs: float | None = None,
    chandelier_dist_slow_mult_longs: float | None = None,
    chandelier_vol_ratio_mult_longs: float | None = None,
    chandelier_dist_fast_mult_longs: float | None = None,
    chandelier_crossover_mult_longs: float | None = None,
    chandelier_atr_mult_longs: float | None = None,
    long_entry_max_bar_return_4h_pct: float | None = None,
    crossover_cooldown_minutes: float | None = None,
    chandelier_rsi_mult_shorts: float | None = None,
    entry_price_dist_from_fast_sma_pct: float | None = None,
    be_activation_rule_dol: tuple[float, float] | list[tuple[float, float]] | None = None,
    precomputed: dict | None = None,
) -> list[dict]:
    """
    Run 4h crossover backtest (crossovers on 4h resampled data; entry at close of the 4h candle that locked in the crossover).
    Pass precomputed (from _precompute_sma_data) to skip SMA computation.
    sl_pct_off_fast_sma: exit long when close <= fast_sma*(1-pct); short when close >= fast_sma*(1+pct); None = off.
    sl_pct_off_entry: hard SL - exit long when close <= entry*(1-pct); short when close >= entry*(1+pct); None = off.
    breakeven_trigger_pct: once unrealized profit reaches this %, move effective stop to entry; None = off.
    be_activation_rule_dol: (trigger_dol, lock_in_dol) for one tier, or list of (trigger, lock_in) for multi-tier; None = off.
    """
    if precomputed is not None:
        data = precomputed
    else:
        data = _precompute_sma_data(df_1m, fast_4h, slow_4h)
    trades, _ = _run_backtest_loop(
        data["close"], data["open"], data["slow_sma"], data["fast_sma"],
        data["high"], data["low"], data["adx"],
        data.get("entry_bullish_arr"), data.get("entry_bearish_arr"),
        data.get("entry_bullish"), data.get("entry_bearish"),
        sl_pct, tp_pct, sl_pct_off_fast_sma, sl_pct_off_entry, breakeven_trigger_pct,
        chandelier_adx_multiplier_longs,
        chandelier_range_position_multiplier_shorts,
        chandelier_range_position_multiplier_longs,
        chandelier_dist_slow_mult_longs,
        chandelier_vol_ratio_mult_longs,
        chandelier_dist_fast_mult_longs,
        chandelier_crossover_mult_longs,
        chandelier_atr_mult_longs,
        data.get("range_position_pct"),
        data.get("atr_ratio"),
        data.get("bar_return_4h_pct"),
        data.get("dist_from_fast_sma_4h_pct"),
        data.get("dist_from_slow_sma_4h_pct"),
        data.get("crossover_strength_pct"),
        data.get("volatility_ratio"),
        long_entry_max_bar_return_4h_pct,
        crossover_cooldown_minutes,
        data.get("rsi_4h"),
        chandelier_rsi_mult_shorts,
        entry_price_dist_from_fast_sma_pct,
        be_activation_rule_dol,
    )
    return trades


def _run_backtest_loop(
    close: pd.Series,
    open_: pd.Series,
    slow_sma: pd.Series,
    fast_sma: pd.Series,
    high: pd.Series,
    low: pd.Series,
    adx: pd.Series,
    entry_bullish_arr: np.ndarray | None,
    entry_bearish_arr: np.ndarray | None,
    entry_bullish: set | None,
    entry_bearish: set | None,
    sl_pct: float,
    tp_pct: float,
    sl_pct_off_fast_sma: float | None = None,
    sl_pct_off_entry: float | None = None,
    breakeven_trigger_pct: float | None = None,
    chandelier_adx_multiplier_longs: float | None = None,
    chandelier_range_position_multiplier_shorts: float | None = None,
    chandelier_range_position_multiplier_longs: float | None = None,
    chandelier_dist_slow_mult_longs: float | None = None,
    chandelier_vol_ratio_mult_longs: float | None = None,
    chandelier_dist_fast_mult_longs: float | None = None,
    chandelier_crossover_mult_longs: float | None = None,
    chandelier_atr_mult_longs: float | None = None,
    range_position_pct: pd.Series | None = None,
    atr_ratio: pd.Series | None = None,
    bar_return_4h_pct: pd.Series | None = None,
    dist_from_fast_sma_4h_pct: pd.Series | None = None,
    dist_from_slow_sma_4h_pct: pd.Series | None = None,
    crossover_strength_pct: pd.Series | None = None,
    volatility_ratio: pd.Series | None = None,
    long_entry_max_bar_return_4h_pct: float | None = None,
    crossover_cooldown_minutes: float | None = None,
    rsi_4h: pd.Series | None = None,
    chandelier_rsi_mult_shorts: float | None = None,
    entry_price_dist_from_fast_sma_pct: float | None = None,
    be_activation_rule_dol: tuple[float, float] | list[tuple[float, float]] | None = None,
) -> tuple[list[dict], int]:
    """Inner backtest loop. Overlapping trades allowed. Chandelier (% trail), breakeven after X%, BE activation rule, then other exits.
    crossover_cooldown_minutes: after any crossover, skip new entries (long or short) for this many minutes."""
    trades = []
    # List of open positions; each dict: entry_time, entry_price, position_size, direction, highest_high, lowest_low, breakeven_activated
    positions: list[dict] = []
    max_open_positions = 0
    
    # Portfolio tracking for compounding
    portfolio_value = STARTING_CAPITAL

    # Convert pandas Series to numpy arrays for faster access
    close_arr = np.asarray(close.values, dtype=np.float64)
    high_arr = np.asarray(high.values, dtype=np.float64)
    low_arr = np.asarray(low.values, dtype=np.float64)
    adx_arr = np.asarray(adx.values, dtype=np.float64) if chandelier_adx_multiplier_longs is not None else None
    slow_sma_arr = np.asarray(slow_sma.values, dtype=np.float64)
    use_fast_sma_for_exit = sl_pct_off_fast_sma is not None
    use_fast_sma_for_entry = entry_price_dist_from_fast_sma_pct is not None and entry_price_dist_from_fast_sma_pct > 0
    fast_sma_arr = np.asarray(fast_sma.values, dtype=np.float64) if (use_fast_sma_for_exit or use_fast_sma_for_entry) else None
    close_index = close.index

    use_range_pos_shorts = chandelier_range_position_multiplier_shorts is not None and range_position_pct is not None
    use_range_pos_longs = chandelier_range_position_multiplier_longs is not None and range_position_pct is not None
    range_pos_arr = np.asarray(range_position_pct.values, dtype=np.float64) if (use_range_pos_shorts or use_range_pos_longs) else None
    use_rsi_shorts = chandelier_rsi_mult_shorts is not None and rsi_4h is not None
    rsi_arr = np.asarray(rsi_4h.values, dtype=np.float64) if use_rsi_shorts else None

    # Arrays for independent Chandelier adjusters
    use_dist_slow = chandelier_dist_slow_mult_longs is not None and dist_from_slow_sma_4h_pct is not None
    use_vol_ratio = chandelier_vol_ratio_mult_longs is not None and volatility_ratio is not None
    use_dist_fast = chandelier_dist_fast_mult_longs is not None and dist_from_fast_sma_4h_pct is not None
    use_crossover = chandelier_crossover_mult_longs is not None and crossover_strength_pct is not None
    use_atr = chandelier_atr_mult_longs is not None and atr_ratio is not None
    dslow_arr = np.asarray(dist_from_slow_sma_4h_pct.values, dtype=np.float64) if use_dist_slow else None
    vol_arr = np.asarray(volatility_ratio.values, dtype=np.float64) if use_vol_ratio else None
    dfast_arr = np.asarray(dist_from_fast_sma_4h_pct.values, dtype=np.float64) if use_dist_fast else None
    cross_arr = np.asarray(crossover_strength_pct.values, dtype=np.float64) if use_crossover else None
    atr_arr = np.asarray(atr_ratio.values, dtype=np.float64) if use_atr else None

    long_max_bar_return = long_entry_max_bar_return_4h_pct
    use_long_bar_filter = long_max_bar_return is not None and bar_return_4h_pct is not None
    bar_return_4h_arr = np.asarray(bar_return_4h_pct.values, dtype=np.float64) if use_long_bar_filter else None

    use_cooldown = crossover_cooldown_minutes is not None and crossover_cooldown_minutes > 0
    cooldown_td = pd.Timedelta(minutes=crossover_cooldown_minutes) if use_cooldown else None

    # Precompute constants
    use_chandelier = CHANDELIER_EXIT
    use_sl_off_entry = sl_pct_off_entry is not None
    use_sl_off_fast_sma = sl_pct_off_fast_sma is not None
    use_breakeven = breakeven_trigger_pct is not None
    # Normalize to list of (trigger_dol, lock_in_dol) sorted by trigger; support single tuple or list of tiers
    if be_activation_rule_dol is None:
        be_tiers: list[tuple[float, float]] = []
    elif isinstance(be_activation_rule_dol, tuple) and len(be_activation_rule_dol) == 2:
        be_tiers = [be_activation_rule_dol]
    elif isinstance(be_activation_rule_dol, list) and len(be_activation_rule_dol) > 0:
        be_tiers = sorted(be_activation_rule_dol, key=lambda x: x[0])
    else:
        be_tiers = []
    use_be_activation = len(be_tiers) > 0
    use_hard_sl = HARD_STOP_LOSS_PCT is not None
    use_hard_tp = HARD_TAKE_PROFIT_DOL is not None
    if use_hard_sl:
        hard_sl_long_threshold = 1.0 - HARD_STOP_LOSS_PCT
        hard_sl_short_threshold = 1.0 + HARD_STOP_LOSS_PCT
    
    if use_sl_off_entry:
        sl_off_entry_long_threshold = 1.0 - sl_pct_off_entry
        sl_off_entry_short_threshold = 1.0 + sl_pct_off_entry
    
    if use_sl_off_fast_sma:
        sl_off_fast_sma_long_threshold = 1.0 - sl_pct_off_fast_sma
        sl_off_fast_sma_short_threshold = 1.0 + sl_pct_off_fast_sma
    
    if use_breakeven:
        breakeven_long_threshold = 1.0 + breakeven_trigger_pct
        breakeven_short_threshold = 1.0 - breakeven_trigger_pct
    
    if use_chandelier:
        chandelier_long_mult = 1.0 - sl_pct
        chandelier_short_mult = 1.0 + sl_pct

    n = len(close_arr)
    use_entry_arrays = entry_bullish_arr is not None and entry_bearish_arr is not None
    last_crossover_time = None
    for i in range(1, n):
        t = close_index[i]
        c = close_arr[i]
        h = high_arr[i]
        l = low_arr[i]
        if use_entry_arrays:
            curr_bull = entry_bullish_arr[i]
            curr_bear = entry_bearish_arr[i]
        else:
            curr_bull = t in (entry_bullish or set())
            curr_bear = t in (entry_bearish or set())

        # Dynamic long filter: don't enter long when 4h bar return at entry > threshold ("super green" = chase)
        if curr_bull and use_long_bar_filter and bar_return_4h_arr is not None and i < len(bar_return_4h_arr):
            br = bar_return_4h_arr[i]
            if pd.notna(br) and float(br) > long_max_bar_return:
                curr_bull = False

        # Crossover cooldown: after any crossover, skip new entries for X minutes
        if (curr_bull or curr_bear) and use_cooldown and last_crossover_time is not None:
            if (t - last_crossover_time) < cooldown_td:
                curr_bull = False
                curr_bear = False
        if curr_bull or curr_bear:
            last_crossover_time = t

        ss_val = slow_sma_arr[i]
        ss = float(ss_val) if ss_val == ss_val and ss_val > 0 else None
        fs = None
        if use_sl_off_fast_sma:
            fs_val = fast_sma_arr[i]
            if fs_val == fs_val and fs_val > 0:
                fs = float(fs_val)
        
        # Entry price distance from fast SMA filter: require price to be X% away from fast SMA
        use_entry_dist_filter = entry_price_dist_from_fast_sma_pct is not None and entry_price_dist_from_fast_sma_pct > 0
        if use_entry_dist_filter:
            if curr_bull:
                # For longs: price must be >= fast_sma * (1 + pct)
                if fast_sma_arr is not None:
                    fs_val = fast_sma_arr[i]
                    if fs_val == fs_val and fs_val > 0:
                        min_price_long = fs_val * (1.0 + entry_price_dist_from_fast_sma_pct)
                        if c < min_price_long:
                            curr_bull = False
            if curr_bear:
                # For shorts: price must be <= fast_sma * (1 - pct)
                if fast_sma_arr is not None:
                    fs_val = fast_sma_arr[i]
                    if fs_val == fs_val and fs_val > 0:
                        max_price_short = fs_val * (1.0 - entry_price_dist_from_fast_sma_pct)
                        if c > max_price_short:
                            curr_bear = False

        # Check exit for each open position (iterate backwards so we can remove in place)
        to_remove = []
        for idx, pos in enumerate(positions):
            entry_price = pos["entry_price"]
            position_size = pos["position_size"]
            is_long = pos.get("is_long", pos["direction"] == "long")
            highest_high = pos["highest_high"]
            lowest_low = pos["lowest_low"]
            breakeven_activated = pos["breakeven_activated"]
            exit_reason = None
            
            # Track unrealized PnL this bar (before exit)
            if is_long:
                unrealized_pnl = (c - entry_price) * position_size
            else:
                unrealized_pnl = (entry_price - c) * position_size
                
            pos["max_unrealized_pnl"] = max(pos["max_unrealized_pnl"], unrealized_pnl)
            pos["max_unrealized_drawdown"] = min(pos["max_unrealized_drawdown"], unrealized_pnl)
            
            entry_bar_idx = pos["entry_bar_idx"]
            if pos["bars_to_max_profit"] is None and unrealized_pnl > 0:
                pos["bars_to_max_profit"] = i - entry_bar_idx
            if unrealized_pnl > 0:
                pos["bars_in_profit"] += 1
            elif unrealized_pnl < 0:
                pos["bars_in_loss"] += 1
            # Ratio bars_in_profit : bars_in_loss passes 1:100 when >= 0.01, and only if trade had meaningful loss bars
            # Require bil >= 100 so we only count trades that were "in the hole" (100+ loss bars) and then reached 1:100
            if not pos.get("ever_passed_bars_ratio_1_100"):
                bip, bil = pos["bars_in_profit"], pos["bars_in_loss"]
                if bil >= 100 and bip / bil >= 0.01:
                    pos["ever_passed_bars_ratio_1_100"] = True

            # Multi-tier profit lock-in: at each trigger_dol, move stop to lock_in_dol (use intrabar high/low)
            if use_be_activation and be_tiers:
                max_profit_this_bar = (h - entry_price) * position_size if is_long else (entry_price - l) * position_size
                lock_in_tier = pos.get("lock_in_tier", -1)
                # Activate first tier or upgrade to next tier if profit reached
                if lock_in_tier < len(be_tiers) - 1 and max_profit_this_bar >= be_tiers[lock_in_tier + 1][0]:
                    next_tier = lock_in_tier + 1
                    pos["lock_in_tier"] = next_tier
                    pos["lock_in_activated"] = True
                    trigger_dol, lock_in_dol = be_tiers[next_tier]
                    if is_long:
                        pos["lock_in_stop_price"] = entry_price + lock_in_dol / position_size
                    else:
                        pos["lock_in_stop_price"] = entry_price - lock_in_dol / position_size
            lock_in_activated = pos.get("lock_in_activated", False)
            lock_in_stop_price = pos.get("lock_in_stop_price")

            # Check lock-in profit exit (before other stops): exit at lock_in_stop_price (current tier)
            # Use intrabar low/high so we trigger when bar touches the stop, and exit at stop price (not close)
            if exit_reason is None and lock_in_activated and lock_in_stop_price is not None:
                if is_long and l <= lock_in_stop_price:
                    exit_reason = "lock_in_profit"
                elif not is_long and h >= lock_in_stop_price:
                    exit_reason = "lock_in_profit"

            # Hard take-profit: exit when unrealized profit reaches HARD_TAKE_PROFIT_DOL; exit at price that locks in that amount
            if exit_reason is None and use_hard_tp and position_size > 0:
                hard_tp_price_long = entry_price + HARD_TAKE_PROFIT_DOL / position_size
                hard_tp_price_short = entry_price - HARD_TAKE_PROFIT_DOL / position_size
                if is_long and h >= hard_tp_price_long:
                    exit_reason = "take_profit"
                elif not is_long and l <= hard_tp_price_short:
                    exit_reason = "take_profit"

            # Hard stop loss: always exit if drawdown reaches HARD_STOP_LOSS_PCT (no position loses more than 6%)
            # Use intrabar low/high so we exit at the stop price when the bar touches it, capping loss at exactly 6%
            if exit_reason is None and use_hard_sl:
                if is_long and l <= entry_price * hard_sl_long_threshold:
                    exit_reason = "hard_sl"
                elif not is_long and h >= entry_price * hard_sl_short_threshold:
                    exit_reason = "hard_sl"

            # Breakeven activation
            if use_breakeven and not breakeven_activated:
                if is_long and h >= entry_price * breakeven_long_threshold:
                    breakeven_activated = True
                    pos["breakeven_activated"] = True
                elif not is_long and l <= entry_price * breakeven_short_threshold:
                    breakeven_activated = True
                    pos["breakeven_activated"] = True

            # Check SL off entry
            if use_sl_off_entry:
                if is_long and c <= entry_price * sl_off_entry_long_threshold:
                    exit_reason = "sl_off_entry"
                elif not is_long and c >= entry_price * sl_off_entry_short_threshold:
                    exit_reason = "sl_off_entry"

            # Check Chandelier exit
            if exit_reason is None and use_chandelier:
                if is_long:
                    highest_high = max(highest_high, h)
                    pos["highest_high"] = highest_high
                    # --- Independent Chandelier adjusters (each acts like ADX: additive terms) ---
                    use_independent = use_dist_slow or use_vol_ratio or use_dist_fast or use_crossover or use_atr
                    if use_independent or chandelier_adx_multiplier_longs is not None or use_range_pos_longs:
                        additive = 0.0
                        if chandelier_adx_multiplier_longs is not None and adx_arr is not None:
                            adx_val = float(adx_arr[i]) if adx_arr[i] == adx_arr[i] else 0.0
                            additive += chandelier_adx_multiplier_longs * adx_val / 100.0
                        # Bad vars: tighten when high (positive term)
                        if use_dist_slow and dslow_arr is not None:
                            nd = max(0.0, min(1.0, dslow_arr[i] / 8.0))
                            additive += chandelier_dist_slow_mult_longs * nd
                        if use_vol_ratio and vol_arr is not None:
                            nv = max(0.0, min(1.0, (vol_arr[i] - 1.0) / 1.0))
                            additive += chandelier_vol_ratio_mult_longs * nv
                        # Good vars: stay wide when high (negative term)
                        if use_dist_fast and dfast_arr is not None:
                            nf = max(0.0, min(1.0, dfast_arr[i] / 5.0))
                            additive -= chandelier_dist_fast_mult_longs * nf
                        if use_crossover and cross_arr is not None:
                            nc = max(0.0, min(1.0, (cross_arr[i] + 2.0) / 7.0))
                            additive -= chandelier_crossover_mult_longs * nc
                        if use_atr and atr_arr is not None:
                            na = max(0.0, min(1.0, (atr_arr[i] - 0.5) / 1.5))
                            additive -= chandelier_atr_mult_longs * na
                        base_trail_pct = sl_pct * (1.0 + additive)
                        if use_range_pos_longs and range_pos_arr is not None:
                            rp = range_pos_arr[i]
                            if rp == rp:
                                rp_f = float(rp)
                                mult = chandelier_range_position_multiplier_longs
                                deviation = (rp_f - 50.0) / 50.0
                                dev_sq = deviation * deviation
                                sign_dev = 1.0 if deviation >= 0 else -1.0
                                factor = 1.0 - mult * 0.5 * sign_dev * dev_sq
                                factor = max(0.5, min(1.5, factor))
                                inv_factor = 1.0 / factor
                                inv_factor = max(0.67, min(2.0, inv_factor))
                                adjusted_trail_pct = base_trail_pct * inv_factor
                            else:
                                adjusted_trail_pct = base_trail_pct
                        else:
                            adjusted_trail_pct = base_trail_pct
                    else:
                        adjusted_trail_pct = sl_pct
                    chandelier_stop = highest_high * (1.0 - adjusted_trail_pct)
                    if breakeven_activated:
                        chandelier_stop = max(entry_price, chandelier_stop)
                    if c <= chandelier_stop:
                        exit_reason = "breakeven" if (breakeven_activated and c <= entry_price) else "chandelier_stop"
                else:
                    lowest_low = min(lowest_low, l)
                    pos["lowest_low"] = lowest_low
                    base_sl = pos.get("effective_sl_pct", sl_pct)
                    if use_rsi_shorts and rsi_arr is not None:
                        rv = rsi_arr[i]
                        if rv == rv and rv >= 50:
                            norm_rsi = max(0.0, min(1.0, (float(rv) - 50.0) / 50.0))
                            additive = chandelier_rsi_mult_shorts * norm_rsi
                            short_sl_pct = base_sl * (1.0 + additive)
                        else:
                            short_sl_pct = base_sl
                    else:
                        short_sl_pct = base_sl
                    short_mult = 1.0 + short_sl_pct
                    chandelier_stop = lowest_low * short_mult
                    if breakeven_activated:
                        chandelier_stop = min(entry_price, chandelier_stop)
                    if c >= chandelier_stop:
                        exit_reason = "breakeven" if (breakeven_activated and c >= entry_price) else "chandelier_stop"

            # Check SL off fast SMA
            if exit_reason is None and use_sl_off_fast_sma and fs is not None:
                if is_long and c <= fs * sl_off_fast_sma_long_threshold:
                    exit_reason = "sl_off_fast_sma"
                elif not is_long and c >= fs * sl_off_fast_sma_short_threshold:
                    exit_reason = "sl_off_fast_sma"

            if exit_reason:
                # Hard stop: exit at the stop price so loss is exactly HARD_STOP_LOSS_PCT (e.g. 6%)
                if exit_reason == "hard_sl" and use_hard_sl:
                    exit_price = entry_price * (hard_sl_long_threshold if is_long else hard_sl_short_threshold)
                elif exit_reason == "lock_in_profit" and lock_in_stop_price is not None:
                    exit_price = lock_in_stop_price  # Lock in $1k; don't use close (could be negative)
                elif exit_reason == "take_profit" and use_hard_tp and position_size > 0:
                    exit_price = entry_price + HARD_TAKE_PROFIT_DOL / position_size if is_long else entry_price - HARD_TAKE_PROFIT_DOL / position_size
                else:
                    exit_price = c
                exit_notional = exit_price * position_size
                entry_notional = pos.get("entry_notional", entry_price * position_size)
                if is_long:
                    gross_pnl = (exit_price - entry_price) * position_size
                else:
                    gross_pnl = (entry_price - exit_price) * position_size
                    
                entry_fee = entry_notional * TAKER_FEE
                exit_fee = exit_notional * (MAKER_FEE if exit_reason == "take_profit" else TAKER_FEE)
                net_pnl = gross_pnl - entry_fee - exit_fee
                
                # Update portfolio value for compounding
                if USE_COMPOUNDING:
                    portfolio_value += net_pnl
                
                trades.append({
                    "entry_time": pos["entry_time"],
                    "exit_time": t,
                    "direction": pos["direction"],
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "slow_sma_at_exit": ss,
                    "exit_reason": exit_reason,
                    "gross_pnl": gross_pnl,
                    "net_pnl": net_pnl,
                    "max_unrealized_pnl": pos["max_unrealized_pnl"],
                    "max_unrealized_drawdown": pos["max_unrealized_drawdown"],
                    "bars_to_max_profit": pos["bars_to_max_profit"],
                    "bars_in_profit": pos["bars_in_profit"],
                    "bars_in_loss": pos["bars_in_loss"],
                    "ever_passed_bars_ratio_1_100": pos.get("ever_passed_bars_ratio_1_100", False),
                })
                to_remove.append(idx)

        # Remove exited positions (reverse order to maintain indices)
        for idx in reversed(to_remove):
            del positions[idx]

        # Flip on crossover: close opposite-direction position at bar close, then we open the new direction below
        if FLIP_ON_CROSSOVER:
            flip_remove = []
            for idx, pos in enumerate(positions):
                entry_price = pos["entry_price"]
                position_size = pos["position_size"]
                is_long = pos.get("is_long", pos["direction"] == "long")
                if curr_bull and not is_long:
                    # Bearish position open; bullish crossover → close short at c, will open long below
                    exit_price = c
                    gross_pnl = (entry_price - exit_price) * position_size
                elif curr_bear and is_long:
                    # Bullish position open; bearish crossover → close long at c, will open short below
                    exit_price = c
                    gross_pnl = (exit_price - entry_price) * position_size
                else:
                    continue
                entry_notional = pos.get("entry_notional", entry_price * position_size)
                exit_notional = exit_price * position_size
                entry_fee = entry_notional * TAKER_FEE
                exit_fee = exit_notional * TAKER_FEE
                net_pnl = gross_pnl - entry_fee - exit_fee
                if USE_COMPOUNDING:
                    portfolio_value += net_pnl
                trades.append({
                    "entry_time": pos["entry_time"],
                    "exit_time": t,
                    "direction": pos["direction"],
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "slow_sma_at_exit": ss,
                    "exit_reason": "flip_crossover",
                    "gross_pnl": gross_pnl,
                    "net_pnl": net_pnl,
                    "max_unrealized_pnl": pos["max_unrealized_pnl"],
                    "max_unrealized_drawdown": pos["max_unrealized_drawdown"],
                    "bars_to_max_profit": pos["bars_to_max_profit"],
                    "bars_in_profit": pos["bars_in_profit"],
                    "bars_in_loss": pos["bars_in_loss"],
                    "ever_passed_bars_ratio_1_100": pos.get("ever_passed_bars_ratio_1_100", False),
                })
                flip_remove.append(idx)
            for idx in reversed(flip_remove):
                del positions[idx]

        # One per direction (or flip mode): block opening another long if we have a long, another short if we have a short
        if FLIP_ON_CROSSOVER or ONE_PER_DIRECTION:
            has_open_long = any(pos.get("is_long", pos["direction"] == "long") for pos in positions)
            has_open_short = any(pos["direction"] == "short" for pos in positions)
        else:
            has_open_long = False
            has_open_short = False
        can_open_more = MAX_OPEN_POSITIONS is None or len(positions) < MAX_OPEN_POSITIONS

        # Open new positions at the close of the candle that just locked in the crossover
        if curr_bull and not has_open_long and can_open_more:
            # Calculate notional: (portfolio / 2) * leverage if compounding (reserves half for second position), else fixed TRADE_NOTIONAL
            if USE_COMPOUNDING:
                notional = (portfolio_value / 2.0) * LEVERAGE
            else:
                notional = TRADE_NOTIONAL
            position_size = notional / c
            positions.append({
                "entry_time": t,
                "entry_price": c,
                "position_size": position_size,
                "entry_notional": notional,
                "is_long": True,
                "direction": "long",
                "highest_high": h,
                "lowest_low": None,
                "breakeven_activated": False,
                "lock_in_activated": False,
                "lock_in_tier": -1,
                "max_unrealized_pnl": 0.0,
                "max_unrealized_drawdown": 0.0,
                "bars_to_max_profit": None,
                "bars_in_profit": 0,
                "bars_in_loss": 0,
                "ever_passed_bars_ratio_1_100": False,
                "entry_bar_idx": i,
            })
        if curr_bear and not has_open_short and can_open_more:
            # Calculate notional: (portfolio / 2) * leverage if compounding (reserves half for second position), else fixed TRADE_NOTIONAL
            if USE_COMPOUNDING:
                notional = (portfolio_value / 2.0) * LEVERAGE
            else:
                notional = TRADE_NOTIONAL
            position_size = notional / c
            short_pos = {
                "entry_time": t,
                "entry_price": c,
                "position_size": position_size,
                "entry_notional": notional,
                "direction": "short",
                "highest_high": None,
                "lowest_low": l,
                "breakeven_activated": False,
                "lock_in_activated": False,
                "lock_in_tier": -1,
                "max_unrealized_pnl": 0.0,
                "max_unrealized_drawdown": 0.0,
                "bars_to_max_profit": None,
                "bars_in_profit": 0,
                "bars_in_loss": 0,
                "ever_passed_bars_ratio_1_100": False,
                "entry_bar_idx": i,
            }
            if use_range_pos_shorts and range_pos_arr is not None:
                rp = range_pos_arr[i]
                if rp == rp:
                    rp_f = float(rp)
                    mult = chandelier_range_position_multiplier_shorts
                    # Squared deviation: small adjustment near 50, stronger at extremes (0 and 100)
                    deviation = (rp_f - 50.0) / 50.0  # in [-1, 1]
                    dev_sq = deviation * deviation
                    sign_dev = 1.0 if deviation >= 0 else -1.0
                    factor = 1.0 - mult * 0.5 * sign_dev * dev_sq
                    factor = max(0.5, min(1.5, factor))
                    short_pos["effective_sl_pct"] = sl_pct * factor
            positions.append(short_pos)

        max_open_positions = max(max_open_positions, len(positions))

    # Close all open positions at end of data
    t_end = close_index[-1]
    c_end = close_arr[-1]
    ss_end_val = slow_sma_arr[-1]
    ss_end = float(ss_end_val) if ss_end_val == ss_end_val else None
    
    for pos in positions:
        exit_price = c_end
        exit_notional = exit_price * pos["position_size"]
        entry_notional = pos.get("entry_notional", pos["entry_price"] * pos["position_size"])
        is_long = pos["direction"] == "long"
        if is_long:
            gross_pnl = (exit_price - pos["entry_price"]) * pos["position_size"]
        else:
            gross_pnl = (pos["entry_price"] - exit_price) * pos["position_size"]
            
        entry_fee = entry_notional * TAKER_FEE
        exit_fee = exit_notional * TAKER_FEE
        net_pnl = gross_pnl - entry_fee - exit_fee
        
        # Update portfolio value for compounding
        if USE_COMPOUNDING:
            portfolio_value += net_pnl
        trades.append({
            "entry_time": pos["entry_time"],
            "exit_time": t_end,
            "direction": pos["direction"],
            "entry_price": pos["entry_price"],
            "exit_price": exit_price,
            "slow_sma_at_exit": ss_end,
            "exit_reason": "end_of_data",
            "gross_pnl": gross_pnl,
            "net_pnl": net_pnl,
            "max_unrealized_pnl": pos["max_unrealized_pnl"],
            "max_unrealized_drawdown": pos["max_unrealized_drawdown"],
            "bars_to_max_profit": pos["bars_to_max_profit"],
            "bars_in_profit": pos["bars_in_profit"],
            "bars_in_loss": pos["bars_in_loss"],
            "ever_passed_bars_ratio_1_100": pos.get("ever_passed_bars_ratio_1_100", False),
        })

    return trades, max_open_positions


def _worker_sma_pair(args: tuple) -> list[dict]:
    """Worker: run backtest for each combo in chunk. Receives arrays dict (from _precomputed_to_arrays)."""
    fast_4h, slow_4h, data, combo_chunk = args
    results = []
    close = data["close"]
    open_ = data["open"]
    slow_sma = data["slow_sma"]
    fast_sma = data["fast_sma"]
    high = data["high"]
    low = data["low"]
    adx = data["adx"]
    entry_bullish_arr = data.get("entry_bullish_arr")
    entry_bearish_arr = data.get("entry_bearish_arr")
    entry_bullish = data.get("entry_bullish")
    entry_bearish = data.get("entry_bearish")

    for (sl_pct, tp_pct, sl_pct_off_fast_sma, sl_pct_off_entry, breakeven_trigger, be_activation_rule_dol, chandelier_adx_mult,
         chandelier_range_pos_mult_shorts, chandelier_rsi_mult_shorts, chandelier_range_pos_mult_longs,
         chandelier_dist_slow_mult, chandelier_vol_ratio_mult, chandelier_dist_fast_mult,
         chandelier_crossover_mult, chandelier_atr_mult, long_max_bar, crossover_cooldown, entry_price_dist_fast_sma) in combo_chunk:
        trades, max_open_positions = _run_backtest_loop(
            close, open_, slow_sma, fast_sma,
            high, low, adx,
            entry_bullish_arr, entry_bearish_arr, entry_bullish, entry_bearish,
            sl_pct, tp_pct, sl_pct_off_fast_sma, sl_pct_off_entry, breakeven_trigger,
            chandelier_adx_mult,
            chandelier_range_pos_mult_shorts,
            chandelier_range_pos_mult_longs,
            chandelier_dist_slow_mult,
            chandelier_vol_ratio_mult,
            chandelier_dist_fast_mult,
            chandelier_crossover_mult,
            chandelier_atr_mult,
            data.get("range_position_pct"),
            data.get("atr_ratio"),
            data.get("bar_return_4h_pct"),
            data.get("dist_from_fast_sma_4h_pct"),
            data.get("dist_from_slow_sma_4h_pct"),
            data.get("crossover_strength_pct"),
            data.get("volatility_ratio"),
            long_max_bar,
            crossover_cooldown,
            data.get("rsi_4h"),
            chandelier_rsi_mult_shorts,
            entry_price_dist_fast_sma,
            be_activation_rule_dol,
        )
        n_trades = len(trades)
        if n_trades > 0:
            # Use list comprehension for faster aggregation
            total_pnl = sum(t["net_pnl"] for t in trades)
            n_wins = sum(1 for t in trades if t["net_pnl"] > 0)
            win_rate = n_wins / n_trades * 100
            avg_pnl = total_pnl / n_trades
            n_passed_ratio_1_100 = sum(1 for t in trades if t.get("ever_passed_bars_ratio_1_100"))
            n_passed_ratio_1_100_profitable = sum(1 for t in trades if t.get("ever_passed_bars_ratio_1_100") and t["net_pnl"] > 0)
        else:
            total_pnl = 0.0
            win_rate = float("nan")
            avg_pnl = float("nan")
            n_passed_ratio_1_100 = 0
            n_passed_ratio_1_100_profitable = 0

        row = {
            "fast_sma_4h": fast_4h, "slow_sma_4h": slow_4h,
            "sl_pct": sl_pct, "tp_pct": tp_pct,
            "n_trades": n_trades, "win_rate": win_rate,
            "total_net_pnl": total_pnl, "avg_net_pnl": avg_pnl,
            "max_open_positions": max_open_positions,
            "n_passed_bars_ratio_1_100": n_passed_ratio_1_100,
            "n_passed_bars_ratio_1_100_profitable": n_passed_ratio_1_100_profitable,
        }
        if CHANDELIER_EXIT:
            row["chandelier_pct"] = sl_pct
        if sl_pct_off_fast_sma is not None:
            row["sl_pct_off_fast_sma"] = sl_pct_off_fast_sma
        if sl_pct_off_entry is not None:
            row["sl_pct_off_entry"] = sl_pct_off_entry
        if breakeven_trigger is not None:
            row["breakeven_trigger_pct"] = breakeven_trigger
        if be_activation_rule_dol is not None:
            row["be_activation_rule_dol"] = be_activation_rule_dol
        if chandelier_adx_mult is not None:
            row["chandelier_adx_multiplier_longs"] = chandelier_adx_mult
        if chandelier_range_pos_mult_shorts is not None:
            row["chandelier_range_position_multiplier_shorts"] = chandelier_range_pos_mult_shorts
        if chandelier_rsi_mult_shorts is not None:
            row["chandelier_rsi_mult_shorts"] = chandelier_rsi_mult_shorts
        if chandelier_range_pos_mult_longs is not None:
            row["chandelier_range_position_multiplier_longs"] = chandelier_range_pos_mult_longs
        if chandelier_dist_slow_mult is not None:
            row["chandelier_dist_slow_mult_longs"] = chandelier_dist_slow_mult
        if chandelier_vol_ratio_mult is not None:
            row["chandelier_vol_ratio_mult_longs"] = chandelier_vol_ratio_mult
        if chandelier_dist_fast_mult is not None:
            row["chandelier_dist_fast_mult_longs"] = chandelier_dist_fast_mult
        if chandelier_crossover_mult is not None:
            row["chandelier_crossover_mult_longs"] = chandelier_crossover_mult
        if chandelier_atr_mult is not None:
            row["chandelier_atr_mult_longs"] = chandelier_atr_mult
        if long_max_bar is not None:
            row["long_entry_max_bar_return_4h_pct"] = long_max_bar
        if crossover_cooldown is not None:
            row["crossover_cooldown_minutes"] = crossover_cooldown
        if entry_price_dist_fast_sma is not None:
            row["entry_price_dist_from_fast_sma_pct"] = entry_price_dist_fast_sma
        results.append(row)
    return results


def _chunk_list(lst: list, n_chunks: int) -> list[list]:
    """Split list into n_chunks sublists (roughly equal size)."""
    if n_chunks <= 0:
        return [lst]
    n = len(lst)
    if n == 0:
        return []
    size = max(1, (n + n_chunks - 1) // n_chunks)
    return [lst[i : i + size] for i in range(0, n, size)]


def main():
    if not DATA_PATH.exists():
        print(f"Error: data not found at {DATA_PATH}")
        print("Run download_binance_eth_4h_perps.py in this directory to fetch 1m data (set SYMBOL to BTCUSDT and save as btc_1m_binance_perps.parquet).")
        return

    print("Loading data...")
    df_1m = pd.read_parquet(DATA_PATH)
    if "open_time" not in df_1m.columns and df_1m.index.name in (None, ""):
        df_1m = df_1m.reset_index()
    if "open_time" not in df_1m.columns:
        if "date" in df_1m.columns:
            df_1m = df_1m.rename(columns={"date": "open_time"})
        else:
            raise ValueError("Expected open_time or date column. Columns: " + str(df_1m.columns.tolist()))

    # Filter by date range
    df_1m["open_time"] = pd.to_datetime(df_1m["open_time"])
    # Match timezone: if data is tz-aware (e.g. UTC from Binance), make start/end tz-aware
    tz = df_1m["open_time"].dt.tz
    if START_DATE is not None:
        start = pd.to_datetime(START_DATE)
        if tz is not None:
            start = start.tz_localize(tz) if start.tzinfo is None else start.tz_convert(tz)
        df_1m = df_1m[df_1m["open_time"] >= start]
    if END_DATE is not None:
        end = pd.to_datetime(END_DATE)
        if tz is not None:
            end = end.tz_localize(tz) if end.tzinfo is None else end.tz_convert(tz)
        df_1m = df_1m[df_1m["open_time"] <= end]
    if df_1m.empty:
        print("Error: no data in date range.")
        return

    print(f"1m bars: {len(df_1m)}, from {df_1m['open_time'].min()} to {df_1m['open_time'].max()}")

    df_1m = df_1m.set_index("open_time").sort_index()
    adx_1m = _compute_adx(df_1m["high"], df_1m["low"], df_1m["close"], period=14)


    bar_hours_range = BAR_HOURS_RANGE if BAR_HOURS_RANGE is not None else [BAR_HOURS]
    print(f"\nGrid backtest: BAR_HOURS_RANGE={bar_hours_range}, FAST_SMA_RANGE={FAST_SMA_RANGE}, SLOW_SMA_RANGE={SLOW_SMA_RANGE}")
    if CHANDELIER_EXIT:
        sl_tp_list = [(p, 0) for p in CHANDELIER_PCT_RANGE]
        print(f"CHANDELIER_PCT_RANGE={CHANDELIER_PCT_RANGE} (% trail below high / above low)")
        print(f"CHANDELIER_ADX_MULTIPLIER_RANGE_LONGS={CHANDELIER_ADX_MULTIPLIER_RANGE_LONGS} (None = normal, value = ADX-adjusted)")
        print(f"CHANDELIER_RANGE_POSITION_MULTIPLIER_RANGE_SHORTS={CHANDELIER_RANGE_POSITION_MULTIPLIER_RANGE_SHORTS} (None = normal, value = range-position-adjusted)")
        print(f"CHANDELIER_RANGE_POSITION_MULTIPLIER_RANGE_LONGS={CHANDELIER_RANGE_POSITION_MULTIPLIER_RANGE_LONGS} (None = normal, value = range-position-adjusted)")
        print(f"Independent adjusters: dist_slow={CHANDELIER_DIST_SLOW_MULT_LONGS}, vol={CHANDELIER_VOL_RATIO_MULT_LONGS}, dist_fast={CHANDELIER_DIST_FAST_MULT_LONGS}, cross={CHANDELIER_CROSSOVER_MULT_LONGS}, atr={CHANDELIER_ATR_MULT_LONGS}")
    else:
        sl_tp_list = [(0.05, 0.075)]
        print("sl_tp_list=(0.05, 0.075) (ratchet mode)")

    # Calculate total combo count
    n_combos = (len(sl_tp_list) * len(SL_PCT_OFF_FAST_SMA_RANGE) * len(SL_PCT_OFF_ENTRY_RANGE) *
                len(BREAKEVEN_TRIGGER_PCT_RANGE) * len(BE_ACTIVATION_RULE_DOL_RANGE) *
                len(CHANDELIER_ADX_MULTIPLIER_RANGE_LONGS) *
                len(CHANDELIER_RANGE_POSITION_MULTIPLIER_RANGE_SHORTS) * len(CHANDELIER_RSI_MULT_SHORTS) *
                len(CHANDELIER_RANGE_POSITION_MULTIPLIER_RANGE_LONGS) * len(CHANDELIER_DIST_SLOW_MULT_LONGS) *
                len(CHANDELIER_VOL_RATIO_MULT_LONGS) * len(CHANDELIER_DIST_FAST_MULT_LONGS) *
                len(CHANDELIER_CROSSOVER_MULT_LONGS) * len(CHANDELIER_ATR_MULT_LONGS) *
                len(LONG_ENTRY_MAX_BAR_RETURN_4H_PCT_RANGE) * len(CROSSOVER_COOLDOWN_MINUTES_RANGE) *
                len(ENTRY_PRICE_DIST_FROM_FAST_SMA_PCT_RANGE))
    
    sma_pairs = [(f, s) for f in FAST_SMA_RANGE for s in SLOW_SMA_RANGE if f < s]
    n_per_sma = len(sma_pairs) * n_combos
    total_full = len(bar_hours_range) * n_per_sma
    
    # Helper: get (sl_pct, tp_pct, ...) combo by index
    def get_combo_by_index(idx):
        ranges = [
            sl_tp_list, SL_PCT_OFF_FAST_SMA_RANGE, SL_PCT_OFF_ENTRY_RANGE, BREAKEVEN_TRIGGER_PCT_RANGE,
            BE_ACTIVATION_RULE_DOL_RANGE,
            CHANDELIER_ADX_MULTIPLIER_RANGE_LONGS, CHANDELIER_RANGE_POSITION_MULTIPLIER_RANGE_SHORTS,
            CHANDELIER_RSI_MULT_SHORTS, CHANDELIER_RANGE_POSITION_MULTIPLIER_RANGE_LONGS,
            CHANDELIER_DIST_SLOW_MULT_LONGS, CHANDELIER_VOL_RATIO_MULT_LONGS, CHANDELIER_DIST_FAST_MULT_LONGS,
            CHANDELIER_CROSSOVER_MULT_LONGS, CHANDELIER_ATR_MULT_LONGS,
            LONG_ENTRY_MAX_BAR_RETURN_4H_PCT_RANGE, CROSSOVER_COOLDOWN_MINUTES_RANGE,
            ENTRY_PRICE_DIST_FROM_FAST_SMA_PCT_RANGE
        ]
        indices = []
        remaining = idx
        for r in ranges:
            n = len(r)
            indices.append(remaining % n)
            remaining //= n
        return (ranges[0][indices[0]][0], ranges[0][indices[0]][1],
                ranges[1][indices[1]], ranges[2][indices[2]], ranges[3][indices[3]], ranges[4][indices[4]],
                ranges[5][indices[5]], ranges[6][indices[6]], ranges[7][indices[7]], ranges[8][indices[8]],
                ranges[9][indices[9]], ranges[10][indices[10]], ranges[11][indices[11]], ranges[12][indices[12]],
                ranges[13][indices[13]], ranges[14][indices[14]], ranges[15][indices[15]], ranges[16][indices[16]],
                ranges[17][indices[17]])
    
    if MAX_COMBOS_TO_TEST is None or MAX_COMBOS_TO_TEST >= total_full:
        combo_list = [
            (sl_pct, tp_pct, sl_pct_off_fast, sl_pct_off_entry, breakeven_trigger, be_activation_rule_dol, chandelier_adx_mult,
             chandelier_range_pos_mult_shorts, chandelier_rsi_mult_shorts, chandelier_range_pos_mult_longs,
             chandelier_dist_slow_mult, chandelier_vol_ratio_mult, chandelier_dist_fast_mult,
             chandelier_crossover_mult, chandelier_atr_mult, long_max_bar, crossover_cooldown, entry_price_dist_fast_sma)
            for (sl_pct, tp_pct) in sl_tp_list
            for sl_pct_off_fast in SL_PCT_OFF_FAST_SMA_RANGE
            for sl_pct_off_entry in SL_PCT_OFF_ENTRY_RANGE
            for breakeven_trigger in BREAKEVEN_TRIGGER_PCT_RANGE
            for be_activation_rule_dol in BE_ACTIVATION_RULE_DOL_RANGE
            for chandelier_adx_mult in CHANDELIER_ADX_MULTIPLIER_RANGE_LONGS
            for chandelier_range_pos_mult_shorts in CHANDELIER_RANGE_POSITION_MULTIPLIER_RANGE_SHORTS
            for chandelier_rsi_mult_shorts in CHANDELIER_RSI_MULT_SHORTS
            for chandelier_range_pos_mult_longs in CHANDELIER_RANGE_POSITION_MULTIPLIER_RANGE_LONGS
            for chandelier_dist_slow_mult in CHANDELIER_DIST_SLOW_MULT_LONGS
            for chandelier_vol_ratio_mult in CHANDELIER_VOL_RATIO_MULT_LONGS
            for chandelier_dist_fast_mult in CHANDELIER_DIST_FAST_MULT_LONGS
            for chandelier_crossover_mult in CHANDELIER_CROSSOVER_MULT_LONGS
            for chandelier_atr_mult in CHANDELIER_ATR_MULT_LONGS
            for long_max_bar in LONG_ENTRY_MAX_BAR_RETURN_4H_PCT_RANGE
            for crossover_cooldown in CROSSOVER_COOLDOWN_MINUTES_RANGE
            for entry_price_dist_fast_sma in ENTRY_PRICE_DIST_FROM_FAST_SMA_PCT_RANGE
        ]
    else:
        combo_list = None
    print(f"CHANDELIER_RANGE_POSITION_MULTIPLIER_RANGE_SHORTS={CHANDELIER_RANGE_POSITION_MULTIPLIER_RANGE_SHORTS}")
    print(f"CHANDELIER_RSI_MULT_SHORTS={CHANDELIER_RSI_MULT_SHORTS} (regression P=3.57e-10: high RSI → tighten)")
    print(f"LONG_ENTRY_MAX_BAR_RETURN_4H_PCT_RANGE={LONG_ENTRY_MAX_BAR_RETURN_4H_PCT_RANGE} (skip long when 4h bar return at entry > value %; None=no filter)")
    print(f"CROSSOVER_COOLDOWN_MINUTES_RANGE={CROSSOVER_COOLDOWN_MINUTES_RANGE} (after any crossover, skip entries for X min; None=no cooldown)")
    print(f"ENTRY_PRICE_DIST_FROM_FAST_SMA_PCT_RANGE={ENTRY_PRICE_DIST_FROM_FAST_SMA_PCT_RANGE} (require price >= fast_sma*(1+pct) for longs, <= fast_sma*(1-pct) for shorts; None=no filter)")
    print(f"SL_PCT_OFF_FAST_SMA_RANGE={SL_PCT_OFF_FAST_SMA_RANGE}")
    print(f"SL_PCT_OFF_ENTRY_RANGE={SL_PCT_OFF_ENTRY_RANGE}")
    print(f"HARD_STOP_LOSS_PCT={HARD_STOP_LOSS_PCT} (always exit if drawdown reaches this %; None=off)")
    print(f"HARD_TAKE_PROFIT_DOL={HARD_TAKE_PROFIT_DOL} (exit when unrealized profit reaches this $; None=off)")
    print(f"BREAKEVEN_TRIGGER_PCT_RANGE={BREAKEVEN_TRIGGER_PCT_RANGE}")
    print(f"BE_ACTIVATION_RULE_DOL_RANGE={BE_ACTIVATION_RULE_DOL_RANGE} (trigger_dol, lock_in_dol; None=off)")

    if MAX_COMBOS_TO_TEST is not None and MAX_COMBOS_TO_TEST < total_full:
        if RANDOM_SEED is not None:
            random.seed(RANDOM_SEED)
        sampled_indices = random.sample(range(total_full), MAX_COMBOS_TO_TEST)
        full_grid = []
        for i in sampled_indices:
            bar_idx = i // n_per_sma
            sub_idx = i % n_per_sma
            bar_hours = bar_hours_range[bar_idx]
            f, s = sma_pairs[sub_idx // n_combos]
            combo = get_combo_by_index(sub_idx % n_combos)
            full_grid.append((bar_hours, f, s, combo))
        print(f"Randomly sampling {MAX_COMBOS_TO_TEST:,} of {total_full:,} combinations (RANDOM_SEED={RANDOM_SEED})")
    else:
        full_grid = [
            (bar_hours, f, s, combo)
            for bar_hours in bar_hours_range
            for f, s in sma_pairs
            for combo in combo_list
        ]
    total_combos = len(full_grid)
    print(f"Combinations to test: {total_combos:,}\n")

    start_time = datetime.now()
    grid_results = []

    for bar_hours in bar_hours_range:
        df_bars = resample_to_4h(df_1m.reset_index(), bar_hours=bar_hours)
        close_4h = df_bars["close"]
        open_4h = df_bars["open"]
        sub_grid = [(f, s, combo) for (bh, f, s, combo) in full_grid if bh == bar_hours]
        if not sub_grid:
            continue

        if USE_MULTIPROCESSING:
            workers = MAX_WORKERS or max(1, (os.cpu_count() or 4) - 1)
            if bar_hours == bar_hours_range[0]:
                print(f"Using {workers} workers for parallel execution\n")
            pairs_in_sub = list({(f, s) for f, s, _ in sub_grid})
            precomputed_by_pair = {
                (f, s): _precompute_sma_data_from_4h(df_1m, close_4h, open_4h, adx_1m, f, s) for f, s in pairs_in_sub
            }
            arrays_by_pair = {k: _precomputed_to_arrays(v) for k, v in precomputed_by_pair.items()}
            by_pair = defaultdict(list)
            for f, s, combo in sub_grid:
                by_pair[(f, s)].append(combo)
            jobs = []
            for (f, s), combos in by_pair.items():
                combo_chunks = _chunk_list(combos, workers)
                for chunk in combo_chunks:
                    if chunk:
                        jobs.append((f, s, arrays_by_pair[(f, s)], chunk))
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futures = {ex.submit(_worker_sma_pair, job): job for job in jobs}
                with tqdm(total=len(sub_grid), desc=f"Bar {bar_hours}h") as pbar:
                    for future in as_completed(futures):
                        chunk_results = future.result()
                        for row in chunk_results:
                            row["bar_hours"] = bar_hours
                        grid_results.extend(chunk_results)
                        pbar.update(len(chunk_results))
        else:
            if bar_hours == bar_hours_range[0]:
                print("Using single-process execution with SMA caching\n")
            cache = {}
            with tqdm(total=len(sub_grid), desc=f"Bar {bar_hours}h") as pbar:
                for fast_4h, slow_4h, (sl_pct, tp_pct, sl_pct_off_fast_sma, sl_pct_off_entry, breakeven_trigger, be_activation_rule_dol, chandelier_adx_mult, chandelier_range_pos_mult_shorts, chandelier_rsi_mult_shorts, chandelier_range_pos_mult_longs, chandelier_dist_slow_mult, chandelier_vol_ratio_mult, chandelier_dist_fast_mult, chandelier_crossover_mult, chandelier_atr_mult, long_max_bar, crossover_cooldown, entry_price_dist_fast_sma) in sub_grid:
                    key = (fast_4h, slow_4h)
                    if key not in cache:
                        cache[key] = _precompute_sma_data_from_4h(df_1m, close_4h, open_4h, adx_1m, fast_4h, slow_4h)
                    precomputed = cache[key]
                    close = precomputed["close"]
                    open_ = precomputed["open"]
                    slow_sma = precomputed["slow_sma"]
                    fast_sma = precomputed["fast_sma"]
                    high = precomputed["high"]
                    low = precomputed["low"]
                    adx = precomputed["adx"]
                    entry_bullish_arr = precomputed.get("entry_bullish_arr")
                    entry_bearish_arr = precomputed.get("entry_bearish_arr")
                    entry_bullish = precomputed.get("entry_bullish")
                    entry_bearish = precomputed.get("entry_bearish")
                    trades, max_open_positions = _run_backtest_loop(
                        close, open_, slow_sma, fast_sma,
                        high, low, adx,
                        entry_bullish_arr, entry_bearish_arr, entry_bullish, entry_bearish,
                        sl_pct, tp_pct, sl_pct_off_fast_sma, sl_pct_off_entry, breakeven_trigger,
                        chandelier_adx_mult,
                        chandelier_range_pos_mult_shorts,
                        chandelier_range_pos_mult_longs,
                        chandelier_dist_slow_mult,
                        chandelier_vol_ratio_mult,
                        chandelier_dist_fast_mult,
                        chandelier_crossover_mult,
                        chandelier_atr_mult,
                        precomputed.get("range_position_pct"),
                        precomputed.get("atr_ratio"),
                        precomputed.get("bar_return_4h_pct"),
                        precomputed.get("dist_from_fast_sma_4h_pct"),
                        precomputed.get("dist_from_slow_sma_4h_pct"),
                        precomputed.get("crossover_strength_pct"),
                        precomputed.get("volatility_ratio"),
                        long_max_bar,
                        crossover_cooldown,
                        precomputed.get("rsi_4h"),
                        chandelier_rsi_mult_shorts,
                        entry_price_dist_fast_sma,
                        be_activation_rule_dol,
                    )
                    n_trades = len(trades)
                    if n_trades > 0:
                        total_pnl = sum(t["net_pnl"] for t in trades)
                        n_wins = sum(1 for t in trades if t["net_pnl"] > 0)
                        win_rate = n_wins / n_trades * 100
                        avg_pnl = total_pnl / n_trades
                        n_passed_ratio_1_100 = sum(1 for t in trades if t.get("ever_passed_bars_ratio_1_100"))
                        n_passed_ratio_1_100_profitable = sum(1 for t in trades if t.get("ever_passed_bars_ratio_1_100") and t["net_pnl"] > 0)
                    else:
                        total_pnl = 0.0
                        win_rate = float("nan")
                        avg_pnl = float("nan")
                        n_passed_ratio_1_100 = 0
                        n_passed_ratio_1_100_profitable = 0
                    row = {
                        "fast_sma_4h": fast_4h, "slow_sma_4h": slow_4h,
                        "sl_pct": sl_pct, "tp_pct": tp_pct,
                        "n_trades": n_trades, "win_rate": win_rate,
                        "total_net_pnl": total_pnl, "avg_net_pnl": avg_pnl,
                        "max_open_positions": max_open_positions,
                        "n_passed_bars_ratio_1_100": n_passed_ratio_1_100,
                        "n_passed_bars_ratio_1_100_profitable": n_passed_ratio_1_100_profitable,
                    }
                    if CHANDELIER_EXIT:
                        row["chandelier_pct"] = sl_pct
                    if sl_pct_off_fast_sma is not None:
                        row["sl_pct_off_fast_sma"] = sl_pct_off_fast_sma
                    if sl_pct_off_entry is not None:
                        row["sl_pct_off_entry"] = sl_pct_off_entry
                    if breakeven_trigger is not None:
                        row["breakeven_trigger_pct"] = breakeven_trigger
                    if be_activation_rule_dol is not None:
                        row["be_activation_rule_dol"] = be_activation_rule_dol
                    if chandelier_adx_mult is not None:
                        row["chandelier_adx_multiplier_longs"] = chandelier_adx_mult
                    if chandelier_range_pos_mult_shorts is not None:
                        row["chandelier_range_position_multiplier_shorts"] = chandelier_range_pos_mult_shorts
                    if chandelier_rsi_mult_shorts is not None:
                        row["chandelier_rsi_mult_shorts"] = chandelier_rsi_mult_shorts
                    if chandelier_range_pos_mult_longs is not None:
                        row["chandelier_range_position_multiplier_longs"] = chandelier_range_pos_mult_longs
                    if chandelier_dist_slow_mult is not None:
                        row["chandelier_dist_slow_mult_longs"] = chandelier_dist_slow_mult
                    if chandelier_vol_ratio_mult is not None:
                        row["chandelier_vol_ratio_mult_longs"] = chandelier_vol_ratio_mult
                    if chandelier_dist_fast_mult is not None:
                        row["chandelier_dist_fast_mult_longs"] = chandelier_dist_fast_mult
                    if chandelier_crossover_mult is not None:
                        row["chandelier_crossover_mult_longs"] = chandelier_crossover_mult
                    if chandelier_atr_mult is not None:
                        row["chandelier_atr_mult_longs"] = chandelier_atr_mult
                    if long_max_bar is not None:
                        row["long_entry_max_bar_return_4h_pct"] = long_max_bar
                    if crossover_cooldown is not None:
                        row["crossover_cooldown_minutes"] = crossover_cooldown
                    if entry_price_dist_fast_sma is not None:
                        row["entry_price_dist_from_fast_sma_pct"] = entry_price_dist_fast_sma
                    row["bar_hours"] = bar_hours
                    grid_results.append(row)
                    pbar.update(1)

    elapsed = datetime.now() - start_time

    df_grid = pd.DataFrame(grid_results)

    # Sort by total PNL descending
    df_grid = df_grid.sort_values("total_net_pnl", ascending=False).reset_index(drop=True)

    # Short column names for output
    _out_cols = {
        "bar_hours": "bar_h",
        "chandelier_pct": "ch_pct",
        "chandelier_adx_multiplier_longs": "adx_m",
        "chandelier_range_position_multiplier_shorts": "rp_m_sh",
        "chandelier_rsi_mult_shorts": "rsi_m_sh",
        "chandelier_range_position_multiplier_longs": "rp_m_lg",
        "chandelier_dist_slow_mult_longs": "dslow_m",
        "chandelier_vol_ratio_mult_longs": "vol_m",
        "chandelier_dist_fast_mult_longs": "dfast_m",
        "chandelier_crossover_mult_longs": "cross_m",
        "chandelier_atr_mult_longs": "atr_m",
        "sl_pct_off_fast_sma": "sl_fsma",
        "sl_pct_off_entry": "sl_entry",
        "breakeven_trigger_pct": "be_pct",
        "be_activation_rule_dol": "profit_protect",
        "long_entry_max_bar_return_4h_pct": "long_max_ret",
        "crossover_cooldown_minutes": "cooldown_m",
        "entry_price_dist_from_fast_sma_pct": "entry_dist_fast",
        "max_open_positions": "max_open",
        "n_passed_bars_ratio_1_100": "n_pass_1_100",
        "n_passed_bars_ratio_1_100_profitable": "n_pass_1_100_profit",
    }
    df_out = df_grid.rename(columns={k: v for k, v in _out_cols.items() if k in df_grid.columns})

    print("\n" + "=" * 60)
    print("GRID BACKTEST COMPLETE")
    print("=" * 60)
    print(f"Time elapsed: {elapsed}")
    print(f"Combinations tested: {len(grid_results):,}")
    best_row = df_grid.iloc[0]
    n_pass = int(best_row.get("n_passed_bars_ratio_1_100", 0))
    n_pass_profit = int(best_row.get("n_passed_bars_ratio_1_100_profitable", 0))
    print(f"Best combo: trades that reached bars_in_profit:bars_in_loss >= 1:100 = {n_pass}; of those closed profitable = {n_pass_profit}")
    print("=" * 60)

    print("\n--- Best 10 (by total net PNL) ---")
    print(df_out.head(10).to_string(index=False))
    print("\n--- Worst 10 (by total net PNL) ---")
    print(df_out.tail(10).to_string(index=False))

    out_file = Path(__file__).resolve().parent / "grid_test_4h_results_testtt.csv"
    df_out.to_csv(out_file, index=False)
    print(f"\nGrid results saved to {out_file}")

    # Save trades for best combo (if it has trades)
    best = df_grid.iloc[0]
    if best["n_trades"] > 0:
        sl_off_fast = best.get("sl_pct_off_fast_sma")
        if pd.isna(sl_off_fast):
            sl_off_fast = None
        else:
            sl_off_fast = float(sl_off_fast)
        sl_off_entry = best.get("sl_pct_off_entry")
        if pd.isna(sl_off_entry):
            sl_off_entry = None
        else:
            sl_off_entry = float(sl_off_entry)
        breakeven = best.get("breakeven_trigger_pct")
        if pd.isna(breakeven):
            breakeven = None
        else:
            breakeven = float(breakeven)
        be_activation_rule_dol = best.get("be_activation_rule_dol")
        if be_activation_rule_dol is None or (isinstance(be_activation_rule_dol, float) and pd.isna(be_activation_rule_dol)):
            be_activation_rule_dol = (BE_ACTIVATION_RULE_DOL_RANGE[0]) if BE_ACTIVATION_RULE_DOL_RANGE and BE_ACTIVATION_RULE_DOL_RANGE[0] is not None else None
        elif isinstance(be_activation_rule_dol, str):
            # CSV stores as "(5000, 1000)" - parse to tuple
            try:
                be_activation_rule_dol = ast.literal_eval(be_activation_rule_dol)
            except (ValueError, SyntaxError):
                be_activation_rule_dol = None
        chandelier_adx_mult = best.get("chandelier_adx_multiplier_longs")
        if pd.isna(chandelier_adx_mult):
            chandelier_adx_mult = None
        else:
            chandelier_adx_mult = float(chandelier_adx_mult)
        chandelier_range_pos_mult_shorts = best.get("chandelier_range_position_multiplier_shorts")
        if pd.isna(chandelier_range_pos_mult_shorts):
            chandelier_range_pos_mult_shorts = None
        else:
            chandelier_range_pos_mult_shorts = float(chandelier_range_pos_mult_shorts)
        chandelier_range_pos_mult_longs = best.get("chandelier_range_position_multiplier_longs")
        if pd.isna(chandelier_range_pos_mult_longs):
            chandelier_range_pos_mult_longs = None
        else:
            chandelier_range_pos_mult_longs = float(chandelier_range_pos_mult_longs)
        def _float_or_none(x):
            v = best.get(x)
            return float(v) if v is not None and pd.notna(v) else None
        chandelier_rsi_mult_shorts = _float_or_none("chandelier_rsi_mult_shorts")
        chandelier_dist_slow_mult = _float_or_none("chandelier_dist_slow_mult_longs")
        chandelier_vol_ratio_mult = _float_or_none("chandelier_vol_ratio_mult_longs")
        chandelier_dist_fast_mult = _float_or_none("chandelier_dist_fast_mult_longs")
        chandelier_crossover_mult = _float_or_none("chandelier_crossover_mult_longs")
        chandelier_atr_mult = _float_or_none("chandelier_atr_mult_longs")
        long_max_bar = _float_or_none("long_entry_max_bar_return_4h_pct")
        crossover_cooldown = _float_or_none("crossover_cooldown_minutes")
        entry_price_dist_fast_sma = _float_or_none("entry_price_dist_from_fast_sma_pct")
        best_bar_hours = best.get("bar_hours")
        if best_bar_hours is not None and not pd.isna(best_bar_hours):
            globals()["BAR_HOURS"] = float(best_bar_hours)
        trades_best = run_backtest(
            df_1m.reset_index(), int(best["fast_sma_4h"]), int(best["slow_sma_4h"]),
            sl_pct=best["sl_pct"], tp_pct=best["tp_pct"],
            sl_pct_off_fast_sma=sl_off_fast, sl_pct_off_entry=sl_off_entry,
            breakeven_trigger_pct=breakeven,
            be_activation_rule_dol=be_activation_rule_dol,
            chandelier_adx_multiplier_longs=chandelier_adx_mult,
            chandelier_range_position_multiplier_shorts=chandelier_range_pos_mult_shorts,
            chandelier_rsi_mult_shorts=chandelier_rsi_mult_shorts,
            chandelier_range_position_multiplier_longs=chandelier_range_pos_mult_longs,
            chandelier_dist_slow_mult_longs=chandelier_dist_slow_mult,
            chandelier_vol_ratio_mult_longs=chandelier_vol_ratio_mult,
            chandelier_dist_fast_mult_longs=chandelier_dist_fast_mult,
            chandelier_crossover_mult_longs=chandelier_crossover_mult,
            chandelier_atr_mult_longs=chandelier_atr_mult,
            long_entry_max_bar_return_4h_pct=long_max_bar,
            crossover_cooldown_minutes=crossover_cooldown,
            entry_price_dist_from_fast_sma_pct=entry_price_dist_fast_sma,
        )
        df_trades = pd.DataFrame(trades_best)
        trades_file = Path(__file__).resolve().parent / "grid_test_4h_trades_best.csv"
        df_trades.to_csv(trades_file, index=False)
        # Top 5 most profitable trades among those that passed bars ratio 1:100 and closed profitable
        if "ever_passed_bars_ratio_1_100" in df_trades.columns:
            passed_profit = df_trades[df_trades["ever_passed_bars_ratio_1_100"] & (df_trades["net_pnl"] > 0)].sort_values("net_pnl", ascending=False).head(5)
            if len(passed_profit) > 0:
                print("\n--- Top 5 most profitable trades (passed bars ratio 1:100, closed profitable) ---")
                cols = ["entry_time", "exit_time", "direction", "entry_price", "exit_price", "net_pnl", "bars_in_profit", "bars_in_loss", "exit_reason"]
                cols = [c for c in cols if c in passed_profit.columns]
                print(passed_profit[cols].to_string(index=False))
            else:
                print("\n--- No trades that passed bars ratio 1:100 and closed profitable ---")
        best_desc = f"bar_hours={best.get('bar_hours', BAR_HOURS)}, fast={best['fast_sma_4h']}, slow={best['slow_sma_4h']}"
        if CHANDELIER_EXIT and "chandelier_pct" in best:
            best_desc += f", chandelier_pct={best['chandelier_pct']}"
        else:
            best_desc += f", sl={best['sl_pct']}, tp={best['tp_pct']}"
        if sl_off_fast is not None:
            best_desc += f", sl_pct_off_fast_sma={sl_off_fast}"
        if sl_off_entry is not None:
            best_desc += f", sl_pct_off_entry={sl_off_entry}"
        if breakeven is not None:
            best_desc += f", breakeven_trigger_pct={breakeven}"
        if be_activation_rule_dol is not None:
            best_desc += f", be_activation_rule_dol={be_activation_rule_dol}"
        if chandelier_adx_mult is not None:
            best_desc += f", chandelier_adx_multiplier_longs={chandelier_adx_mult}"
        if chandelier_range_pos_mult_shorts is not None:
            best_desc += f", chandelier_range_position_multiplier_shorts={chandelier_range_pos_mult_shorts}"
        if chandelier_rsi_mult_shorts is not None:
            best_desc += f", chandelier_rsi_mult_shorts={chandelier_rsi_mult_shorts}"
        if chandelier_range_pos_mult_longs is not None:
            best_desc += f", chandelier_range_position_multiplier_longs={chandelier_range_pos_mult_longs}"
        if chandelier_dist_slow_mult is not None:
            best_desc += f", dist_slow_mult={chandelier_dist_slow_mult}"
        if chandelier_vol_ratio_mult is not None:
            best_desc += f", vol_ratio_mult={chandelier_vol_ratio_mult}"
        if chandelier_dist_fast_mult is not None:
            best_desc += f", dist_fast_mult={chandelier_dist_fast_mult}"
        if chandelier_crossover_mult is not None:
            best_desc += f", crossover_mult={chandelier_crossover_mult}"
        if chandelier_atr_mult is not None:
            best_desc += f", atr_mult={chandelier_atr_mult}"
        if long_max_bar is not None:
            best_desc += f", long_entry_max_bar_return_4h_pct={long_max_bar}"
        if crossover_cooldown is not None:
            best_desc += f", crossover_cooldown_minutes={crossover_cooldown}"
        if entry_price_dist_fast_sma is not None:
            best_desc += f", entry_price_dist_from_fast_sma_pct={entry_price_dist_fast_sma}"
        print(f"Best combo ({best_desc}) trades saved to {trades_file}")


if __name__ == "__main__":
    main()
