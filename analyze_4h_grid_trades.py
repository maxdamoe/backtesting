"""
Run a single 4h grid combo and output individual trades in double_down_entry format.

Uses same logic as backtester/4h_grid_test.py:
- Entry at close of the 4h candle that just locked in the crossover.
- Overlapping trades allowed (new position on every crossover).
- Exits: Chandelier (% trail), optional ADX-adjusted Chandelier for longs, optional range-position-adjusted for shorts,
  optional SL off fast SMA, optional hard SL off entry, optional breakeven after X%.

For identical results to the grid test, use 1m data for the backtest (BACKTEST_DATA_PATH). Indicators use 15m (DATA_PATH).
Edit the CONFIG block for trade conditions. Override with CLI. Use --start and --end to limit the date range.
"""

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import numpy as np

# Mock tqdm before loading 4h_grid_test (avoids hard dependency)
class _TqdmMock:
    def __init__(self, iterable=None, *args, **kwargs):
        self.iterable = iterable

    def __iter__(self):
        return iter(self.iterable if self.iterable is not None else [])

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def update(self, n=1):
        pass


sys.modules["tqdm"] = type(sys)("tqdm")
sys.modules["tqdm"].tqdm = _TqdmMock

# src -> momentum -> strategies -> project root
_root = Path(__file__).resolve().parents[3]
_backtester_dir = _root / "backtester"

# Load 4h_grid_test (filename starts with digit, use importlib)
_spec = importlib.util.spec_from_file_location(
    "four_h_grid_test",
    _backtester_dir / "4h_grid_test.py",
)
_four_h = importlib.util.module_from_spec(_spec)
sys.path.insert(0, str(_backtester_dir.parent))
_spec.loader.exec_module(_four_h)

run_backtest = _four_h.run_backtest

############################################
# CONFIG - edit these for manual 4h trade conditions (like double_down_entry_test)
############################################

# Strategy parameters: base sizing and fees
TRADE_NOTIONAL = 100000   # Dollar amount per trade
TAKER_FEE = 0.00045      # Trading fee (0.045%)
MAKER_FEE = 0.00015      # Trading fee (0.015%)

# 4h SMA crossover: periods in 4h bars. Fast must be < slow.
FAST_SMA_4H = 13
SLOW_SMA_4H = 15

# Chandelier exit: trail by % below high (long) / above low (short). e.g. 0.12 = 12%
CHANDELIER_PCT = 0.055

# Chandelier modifiers (None = normal Chandelier; same as 4h_grid_test grid)
# ADX-adjusted for longs: trail tightens as ADX increases. e.g. 0.5 → trail_pct = sl_pct * (1 + 0.5*ADX/100)
CHANDELIER_ADX_MULTIPLIER_LONGS = None
# Range-position-adjusted for shorts: squared deviation so extremes (0, 100) get stronger effect, middle (~50) near 1.0.
# Formula in backtester: deviation = (rp - 50)/50; factor = 1 - mult*0.5*sign(dev)*dev²; effective_sl_pct = sl_pct * clip(factor, 0.5, 1.5)
CHANDELIER_RANGE_POSITION_MULTIPLIER_SHORTS = None

# Take profit % (ratchet mode only; unused when Chandelier exit)
TP_PCT = 0.0

# Optional exits (None = disabled)
SL_PCT_OFF_FAST_SMA = None   # exit long when close <= fast_sma*(1-pct); short when close >= fast_sma*(1+pct)
SL_PCT_OFF_ENTRY = None      # hard SL: exit long when close <= entry*(1-pct); short when close >= entry*(1+pct)
BREAKEVEN_TRIGGER_PCT = None # once unrealized profit reaches this %, move effective stop to entry

# Additional grid params (None = off); included in output CSV columns
CHANDELIER_RSI_MULT_SHORTS = None
CHANDELIER_DIST_SLOW_MULT_LONGS = None
CHANDELIER_DIST_FAST_MULT_LONGS = None
CHANDELIER_CROSSOVER_MULT_LONGS = None
CHANDELIER_VOL_RATIO_MULT_LONGS = None
ENTRY_PRICE_DIST_FROM_FAST_SMA_PCT = None
CROSSOVER_COOLDOWN_MINUTES = None

# Date range for backtest (None = no limit)
START_DATE = "2025-01-01"
END_DATE = None

# Backtest data: use 1m for identical results to 4h_grid_test; fallback to 15m if 1m missing
BACKTEST_DATA_PATH = _root / "fetch_data" / "data" / "ETHUSDT" / "1m.parquet"
# Indicator computation uses 15m (same lookbacks as analyzer design)
DATA_PATH = _root / "fetch_data" / "data" / "ETHUSDT" / "15m.parquet"

# Output file
OUTPUT_CSV = Path(__file__).resolve().parent / "4h_grid_single_combo_trades.csv"

# Apply our config to the 4h backtest module (fees, notional)
_four_h.TRADE_NOTIONAL = TRADE_NOTIONAL
_four_h.TAKER_FEE = TAKER_FEE
_four_h.MAKER_FEE = MAKER_FEE
_four_h.ONE_PER_DIRECTION = False  # Allow multiple longs/shorts (no cap per direction)

def _max_open_positions(trades: list[dict]) -> int:
    """Compute max concurrent positions from trades (entry_time, exit_time)."""
    if not trades:
        return 0
    events = []
    for t in trades:
        events.append((t["entry_time"], 1))
        events.append((t["exit_time"], -1))
    events.sort(key=lambda x: (x[0], -x[1]))  # entries before exits at same time
    current, max_pos = 0, 0
    for _, delta in events:
        current += delta
        max_pos = max(max_pos, current)
    return max_pos


def _safe_float(x) -> float | None:
    """Return float(x) if x is not None/NaN, else None."""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


# Indicator periods
_RSI_PERIOD_4H = 14
_ATR_PERIOD = 14
_ATR_MEDIAN_LOOKBACK = 50
_VOL_SHORT = 20
_VOL_LONG = 80
_RANGE_LOOKBACK = 20
_BB_PERIOD = 20
_BB_STD = 2


def _bar_resample_freq(bar_hours: float) -> str:
    """Pandas resample frequency from bar_hours (e.g. 4.0 -> '240min', 3.5 -> '210min')."""
    minutes = int(round(bar_hours * 60))
    return f"{minutes}min"


def _resample_15m_to_4h(df: pd.DataFrame, bar_hours: float = 4.0) -> pd.DataFrame:
    """Resample 15m OHLC to bar_hours (label='right', closed='right'). Index = bar end time."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in df.columns:
        agg["volume"] = "sum"
    return df.resample(_bar_resample_freq(bar_hours), label="right", closed="right").agg(agg).dropna(how="all")


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI = 100 - (100 / (1 + RS)), RS = avg gain / avg loss (Wilder)."""
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _reindex_4h_to_15m(series_4h: pd.Series, index_15m: pd.Index) -> pd.Series:
    """Map 4h series to 15m index: each 15m bar gets the last-closed 4h bar value (ffill)."""
    return series_4h.reindex(index_15m).ffill()


def _compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """ADX (Average Directional Index) for trend strength. 0–100 scale."""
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
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.rolling(window=period).mean()


def compute_indicators_at_entry(df_15m: pd.DataFrame, fast_4h: int = 7, slow_4h: int = 18, bar_hours: float = 4.0) -> pd.DataFrame:
    """
    Compute 11 indicators at each 15m bar (RSI, ATR, volatility, BB width, and 7 more) for entry/exit analysis.
    Includes: bar_return_4h_pct, dist_from_fast/slow_sma_4h_pct, rsi_4h, volatility_ratio, crossover_strength_pct,
    prior_trend_bars_4h, atr_ratio, range_position_pct, intrabar_range_4h_pct, bb_width_pct.
    Returns DataFrame with same index and 11 columns (all at 15m bar level). Look up at entry_time and exit_time for open/close.
    """
    df = df_15m.set_index("open_time") if "open_time" in df_15m.columns else df_15m
    df = df.sort_index()
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    open_ = df["open"].astype(float)
    index_15m = df.index

    # ---- 4h series (then reindex to 15m for "last closed bar" at each 15m bar) ----
    df_4h = _resample_15m_to_4h(df, bar_hours=bar_hours)
    if df_4h.empty or len(df_4h) < slow_4h:
        return pd.DataFrame(index=index_15m)

    open_4h = df_4h["open"]
    high_4h = df_4h["high"]
    low_4h = df_4h["low"]
    close_4h = df_4h["close"]

    # 1. Bar return of the 4h candle that just closed (%)
    bar_return_4h = (close_4h - open_4h) / open_4h.replace(0, np.nan) * 100
    bar_return_4h_pct = _reindex_4h_to_15m(bar_return_4h, index_15m)

    # 2–3. Distance from 4h fast/slow SMA at entry (%; positive = above MA)
    fast_sma_4h = close_4h.rolling(window=fast_4h).mean()
    slow_sma_4h = close_4h.rolling(window=slow_4h).mean()
    fast_4h_on_15m = _reindex_4h_to_15m(fast_sma_4h, index_15m)
    slow_4h_on_15m = _reindex_4h_to_15m(slow_sma_4h, index_15m)
    dist_from_fast_sma_4h_pct = (close - fast_4h_on_15m) / fast_4h_on_15m.replace(0, np.nan) * 100
    dist_from_slow_sma_4h_pct = (close - slow_4h_on_15m) / slow_4h_on_15m.replace(0, np.nan) * 100

    # 4. RSI on 4h closes
    rsi_4h = _compute_rsi(close_4h, _RSI_PERIOD_4H)
    rsi_4h_on_15m = _reindex_4h_to_15m(rsi_4h, index_15m)

    # 5. Volatility ratio (15m): short-term vol / long-term vol. >1 = expanding vol.
    returns_15m = close.pct_change()
    vol_short = returns_15m.rolling(window=_VOL_SHORT).std() * 100
    vol_long = returns_15m.rolling(window=_VOL_LONG).std().replace(0, np.nan) * 100
    volatility_ratio = (vol_short / vol_long).replace([np.inf, -np.inf], np.nan)

    # 6. Crossover strength: (fast_sma - slow_sma) / slow_sma * 100 at 4h bar
    crossover_strength_4h = (fast_sma_4h - slow_sma_4h) / slow_sma_4h.replace(0, np.nan) * 100
    crossover_strength_pct = _reindex_4h_to_15m(crossover_strength_4h, index_15m)

    # 7. Prior trend bars: consecutive 4h bars in same direction (close>open = up, close<open = down)
    direction_4h = np.where(close_4h > open_4h, 1, np.where(close_4h < open_4h, -1, 0))
    direction_4h = pd.Series(direction_4h, index=df_4h.index)
    # Count consecutive same-direction bars (reset on flip)
    prior_trend_bars_4h = (
        direction_4h.groupby((direction_4h != direction_4h.shift(1)).cumsum())
        .cumcount()
        .astype(float)
    )
    prior_trend_bars_4h_on_15m = _reindex_4h_to_15m(prior_trend_bars_4h, index_15m)

    # 8. ATR ratio (15m): current ATR / median ATR over longer window. >1 = elevated volatility.
    atr_15m = (
        pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ], axis=1).max(axis=1).rolling(window=_ATR_PERIOD).mean()
    )
    atr_median = atr_15m.rolling(window=_ATR_MEDIAN_LOOKBACK).median().replace(0, np.nan)
    atr_ratio = (atr_15m / atr_median).replace([np.inf, -np.inf], np.nan)

    # 9. Range position (15m): where price is in the last N-bar range. 0 = at low, 100 = at high.
    high_20 = high.rolling(window=_RANGE_LOOKBACK).max()
    low_20 = low.rolling(window=_RANGE_LOOKBACK).min()
    range_20 = (high_20 - low_20).replace(0, np.nan)
    range_position_pct = (close - low_20) / range_20 * 100

    # 10. Intrabar range of the 4h bar that just closed (high-low as % of open). Chop/volatility.
    intrabar_range_4h = (high_4h - low_4h) / open_4h.replace(0, np.nan) * 100
    intrabar_range_4h_pct = _reindex_4h_to_15m(intrabar_range_4h, index_15m)

    # 11. Bollinger Band width % (15m): (upper - lower) / middle * 100. Measures volatility/expansion.
    bb_mid = close.rolling(window=_BB_PERIOD).mean()
    bb_std = close.rolling(window=_BB_PERIOD).std()
    bb_upper = bb_mid + _BB_STD * bb_std
    bb_lower = bb_mid - _BB_STD * bb_std
    bb_width_pct = (bb_upper - bb_lower) / bb_mid.replace(0, np.nan) * 100

    # 12–16. Additional 4h indicators
    adx_4h = _compute_adx(high_4h, low_4h, close_4h, period=_ATR_PERIOD)
    adx_4h_on_15m = _reindex_4h_to_15m(adx_4h, index_15m)
    vol_ratio_4h = pd.Series(np.nan, index=df_4h.index)
    if "volume" in df_4h.columns:
        vol_4h = df_4h["volume"]
        vol_avg_20 = vol_4h.rolling(window=20).mean().replace(0, np.nan)
        vol_ratio_4h = (vol_4h / vol_avg_20).replace([np.inf, -np.inf], np.nan)
    volume_ratio_4h = _reindex_4h_to_15m(vol_ratio_4h, index_15m)
    prev_bar_return_4h_pct = _reindex_4h_to_15m(bar_return_4h.shift(1), index_15m)
    sma20_4h = close_4h.rolling(window=20).mean().replace(0, np.nan)
    dist_from_20sma_4h_pct = _reindex_4h_to_15m((close_4h - sma20_4h) / sma20_4h * 100, index_15m)
    range_4h = (high_4h - low_4h).replace(0, np.nan)
    bar_body_pct_4h = _reindex_4h_to_15m((close_4h - open_4h).abs() / range_4h * 100, index_15m)

    # Price position within 4h bar range (0–100)
    high_4h_on_15m = _reindex_4h_to_15m(high_4h, index_15m)
    low_4h_on_15m = _reindex_4h_to_15m(low_4h, index_15m)
    range_4h_on_15m = (high_4h_on_15m - low_4h_on_15m).replace(0, np.nan)
    price_in_4h_range_pct = (close - low_4h_on_15m) / range_4h_on_15m * 100

    # Candle counts (green/red in last N 15m bars)
    is_green_15m = (close > open_).astype(float)
    is_red_15m = (close < open_).astype(float)
    n_green_15m_4 = is_green_15m.rolling(4).sum()
    n_red_15m_4 = is_red_15m.rolling(4).sum()
    n_green_15m_8 = is_green_15m.rolling(8).sum()
    n_red_15m_8 = is_red_15m.rolling(8).sum()
    n_green_15m_16 = is_green_15m.rolling(16).sum()
    n_red_15m_16 = is_red_15m.rolling(16).sum()

    # Lagged (15m = 1 bar, 30m = 2 bars)
    rsi_4h_15m_ago = rsi_4h_on_15m.shift(1)
    rsi_4h_30m_ago = rsi_4h_on_15m.shift(2)
    bar_return_4h_15m_ago = bar_return_4h_pct.shift(1)
    bar_return_4h_30m_ago = bar_return_4h_pct.shift(2)
    range_position_15m_ago = range_position_pct.shift(1)
    range_position_30m_ago = range_position_pct.shift(2)
    dist_fast_sma_15m_ago = dist_from_fast_sma_4h_pct.shift(1)
    dist_slow_sma_15m_ago = dist_from_slow_sma_4h_pct.shift(1)
    atr_ratio_15m_ago = atr_ratio.shift(1)
    bb_width_15m_ago = bb_width_pct.shift(1)
    volatility_ratio_15m_ago = volatility_ratio.shift(1)

    # Deltas (slopes: change from 15m/30m before to now)
    rsi_4h_delta_15m = rsi_4h_on_15m - rsi_4h_15m_ago
    rsi_4h_delta_30m = rsi_4h_on_15m - rsi_4h_30m_ago
    bar_return_4h_delta_15m = bar_return_4h_pct - bar_return_4h_15m_ago
    bar_return_4h_delta_30m = bar_return_4h_pct - bar_return_4h_30m_ago
    range_position_delta_15m = range_position_pct - range_position_15m_ago
    range_position_delta_30m = range_position_pct - range_position_30m_ago
    dist_fast_sma_delta_15m = dist_from_fast_sma_4h_pct - dist_fast_sma_15m_ago
    dist_slow_sma_delta_15m = dist_from_slow_sma_4h_pct - dist_slow_sma_15m_ago
    atr_ratio_delta_15m = atr_ratio - atr_ratio_15m_ago
    bb_width_delta_15m = bb_width_pct - bb_width_15m_ago
    volatility_ratio_delta_15m = volatility_ratio - volatility_ratio_15m_ago

    out = pd.DataFrame(
        {
            "bar_return_4h_pct": bar_return_4h_pct,
            "dist_from_fast_sma_4h_pct": dist_from_fast_sma_4h_pct,
            "dist_from_slow_sma_4h_pct": dist_from_slow_sma_4h_pct,
            "rsi_4h": rsi_4h_on_15m,
            "volatility_ratio": volatility_ratio,
            "crossover_strength_pct": crossover_strength_pct,
            "prior_trend_bars_4h": prior_trend_bars_4h_on_15m,
            "atr_ratio": atr_ratio,
            "range_position_pct": range_position_pct,
            "intrabar_range_4h_pct": intrabar_range_4h_pct,
            "bb_width_pct": bb_width_pct,
            "adx_4h": adx_4h_on_15m,
            "volume_ratio_4h": volume_ratio_4h,
            "prev_bar_return_4h_pct": prev_bar_return_4h_pct,
            "dist_from_20sma_4h_pct": dist_from_20sma_4h_pct,
            "bar_body_pct_4h": bar_body_pct_4h,
            "price_in_4h_range_pct": price_in_4h_range_pct,
            "n_green_15m_4": n_green_15m_4,
            "n_red_15m_4": n_red_15m_4,
            "n_green_15m_8": n_green_15m_8,
            "n_red_15m_8": n_red_15m_8,
            "n_green_15m_16": n_green_15m_16,
            "n_red_15m_16": n_red_15m_16,
            "rsi_4h_15m_ago": rsi_4h_15m_ago,
            "rsi_4h_30m_ago": rsi_4h_30m_ago,
            "bar_return_4h_15m_ago": bar_return_4h_15m_ago,
            "bar_return_4h_30m_ago": bar_return_4h_30m_ago,
            "range_position_15m_ago": range_position_15m_ago,
            "range_position_30m_ago": range_position_30m_ago,
            "dist_fast_sma_15m_ago": dist_fast_sma_15m_ago,
            "dist_slow_sma_15m_ago": dist_slow_sma_15m_ago,
            "atr_ratio_15m_ago": atr_ratio_15m_ago,
            "bb_width_15m_ago": bb_width_15m_ago,
            "volatility_ratio_15m_ago": volatility_ratio_15m_ago,
            "rsi_4h_delta_15m": rsi_4h_delta_15m,
            "rsi_4h_delta_30m": rsi_4h_delta_30m,
            "bar_return_4h_delta_15m": bar_return_4h_delta_15m,
            "bar_return_4h_delta_30m": bar_return_4h_delta_30m,
            "range_position_delta_15m": range_position_delta_15m,
            "range_position_delta_30m": range_position_delta_30m,
            "dist_fast_sma_delta_15m": dist_fast_sma_delta_15m,
            "dist_slow_sma_delta_15m": dist_slow_sma_delta_15m,
            "atr_ratio_delta_15m": atr_ratio_delta_15m,
            "bb_width_delta_15m": bb_width_delta_15m,
            "volatility_ratio_delta_15m": volatility_ratio_delta_15m,
        },
        index=index_15m,
    )
    return out


def get_indicators_for_trade(timestamp, df_indicators: pd.DataFrame, prefix: str = "at_entry_") -> dict:
    """Look up indicator values at timestamp. Returns dict with given prefix (e.g. at_entry_* or at_exit_*)."""
    try:
        ts = pd.Timestamp(timestamp)
        if ts.tzinfo is not None and df_indicators.index.tz is None:
            ts = ts.tz_localize(None)
        elif ts.tzinfo is None and df_indicators.index.tz is not None:
            ts = ts.tz_localize(df_indicators.index.tz)
    except Exception:
        return {f"{prefix}{c}": np.nan for c in df_indicators.columns}
    if ts in df_indicators.index:
        row = df_indicators.loc[ts]
    else:
        try:
            idx = df_indicators.index.get_indexer([ts], method="nearest")[0]
            if 0 <= idx < len(df_indicators):
                row = df_indicators.iloc[idx]
            else:
                return {f"{prefix}{c}": np.nan for c in df_indicators.columns}
        except Exception:
            return {f"{prefix}{c}": np.nan for c in df_indicators.columns}
    return {f"{prefix}{k}": (float(v) if pd.notna(v) else np.nan) for k, v in row.items()}


def _load_ohlc(path: Path, start_date: str | None, end_date: str | None) -> pd.DataFrame:
    """Load parquet OHLC, apply date filter. Requires open_time column."""
    if not path.exists():
        raise FileNotFoundError(f"Data not found at {path}. Run fetch_data/download_perps.py first.")
    df = pd.read_parquet(path)
    if "open_time" not in df.columns and df.index.name in (None, ""):
        df = df.reset_index()
    if "open_time" not in df.columns:
        raise ValueError("Expected open_time column.")
    df["open_time"] = pd.to_datetime(df["open_time"])
    start = pd.to_datetime(start_date) if start_date else (pd.to_datetime(START_DATE) if START_DATE else None)
    end = pd.to_datetime(end_date) if end_date else (pd.to_datetime(END_DATE) if END_DATE else None)
    if start is not None:
        df = df[df["open_time"] >= start]
    if end is not None:
        df = df[df["open_time"] <= end]
    if df.empty:
        raise ValueError("No data in date range.")
    return df


def load_15m_data(
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Load and filter 15m ETHUSDT data for indicator computation."""
    return _load_ohlc(DATA_PATH, start_date, end_date)


def load_backtest_data(
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Load data for run_backtest: 1m if available (matches 4h_grid_test), else 15m."""
    path = BACKTEST_DATA_PATH if BACKTEST_DATA_PATH.exists() else DATA_PATH
    return _load_ohlc(path, start_date, end_date)


def trade_to_double_down_format(
    t: dict,
    indicators_at_entry: dict | None = None,
    indicators_at_exit: dict | None = None,
) -> dict:
    """Convert 4h_grid trade dict to double_down_entry-style row. Merge at_entry_* and at_exit_* indicators when provided."""
    entry_time = t["entry_time"]
    exit_time = t["exit_time"]
    entry_price = t["entry_price"]
    exit_price = t["exit_price"]
    gross_pnl = t["gross_pnl"]
    net_pnl = t["net_pnl"]
    direction = t["direction"]

    # Base position size at entry (TRADE_NOTIONAL / entry_price)
    position_size = TRADE_NOTIONAL / entry_price if entry_price > 0 else float("nan")

    # Chandelier/4h grid uses dynamic exit; no fixed TP/SL
    take_profit_price = np.nan
    stop_loss_price = np.nan

    total_fees = gross_pnl - net_pnl
    entry_fee = TRADE_NOTIONAL * TAKER_FEE
    exit_fee = total_fees - entry_fee

    return_pct = (net_pnl / TRADE_NOTIONAL) * 100 if TRADE_NOTIONAL else float("nan")

    duration_min = (exit_time - entry_time).total_seconds() / 60
    open_1000_min = duration_min >= 1000  # Match double_down_entry's DOUBLE_DOWN_MINUTES

    # Trade dynamics (from backtest)
    max_unrealized_pnl = t.get("max_unrealized_pnl", np.nan)
    max_unrealized_drawdown = t.get("max_unrealized_drawdown", np.nan)
    bars_to_max_profit = t.get("bars_to_max_profit", np.nan)
    bars_in_profit = t.get("bars_in_profit", 0)
    bars_in_loss = t.get("bars_in_loss", 0)
    total_bars = bars_in_profit + bars_in_loss
    pct_time_in_profit = (bars_in_profit / total_bars * 100) if total_bars > 0 else np.nan
    
    # Price distance traveled
    price_move_pct = (
        ((exit_price - entry_price) / entry_price * 100) if direction == "long"
        else ((entry_price - exit_price) / entry_price * 100)
    )
    
    # Entry timing
    entry_dt = pd.Timestamp(entry_time)
    entry_day_of_week = entry_dt.dayofweek  # 0=Monday, 6=Sunday
    entry_hour = entry_dt.hour
    
    # Max profit/drawdown as % of notional
    max_profit_pct = (max_unrealized_pnl / TRADE_NOTIONAL * 100) if pd.notna(max_unrealized_pnl) else np.nan
    max_drawdown_pct = (max_unrealized_drawdown / TRADE_NOTIONAL * 100) if pd.notna(max_unrealized_drawdown) else np.nan
    
    # Giveback: how much profit we gave back from max (negative = we gave back profit, positive = we recovered from drawdown)
    giveback = (max_unrealized_pnl - net_pnl) if pd.notna(max_unrealized_pnl) else np.nan
    giveback_pct = (giveback / TRADE_NOTIONAL * 100) if pd.notna(giveback) else np.nan
    

    row = {
        "entry_time": entry_time,
        "exit_time": exit_time,
        "direction": direction,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "position_size": position_size,
        "take_profit_price": take_profit_price,
        "stop_loss_price": stop_loss_price,
        "exit_reason": t["exit_reason"],
        "gross_pnl": gross_pnl,
        "entry_fee": entry_fee,
        "exit_fee": exit_fee,
        "total_fees": total_fees,
        "net_pnl": net_pnl,
        "return_pct": return_pct,
        "duration_minutes": duration_min,
        "open_1000_min": open_1000_min,
        # Trade dynamics
        "max_unrealized_pnl": max_unrealized_pnl,
        "max_unrealized_drawdown": max_unrealized_drawdown,
        "max_profit_pct": max_profit_pct,
        "max_drawdown_pct": max_drawdown_pct,
        "giveback": giveback,
        "giveback_pct": giveback_pct,
        "bars_to_max_profit": bars_to_max_profit,
        "bars_in_profit": bars_in_profit,
        "bars_in_loss": bars_in_loss,
        "pct_time_in_profit": pct_time_in_profit,
        "price_move_pct": price_move_pct,
        # Entry timing
        "entry_day_of_week": entry_day_of_week,
        "entry_hour": entry_hour,
    }
    if indicators_at_entry:
        row.update(indicators_at_entry)
    if indicators_at_exit:
        row.update(indicators_at_exit)
    return row


def run_and_save(
    fast_4h: int,
    slow_4h: int,
    sl_pct: float,
    tp_pct: float,
    start_date: str | None,
    end_date: str | None,
    output_path: Path,
    sl_pct_off_fast_sma: float | None = None,
    sl_pct_off_entry: float | None = None,
    breakeven_trigger_pct: float | None = None,
    chandelier_adx_multiplier_longs: float | None = None,
    chandelier_range_position_multiplier_shorts: float | None = None,
    chandelier_rsi_mult_shorts: float | None = None,
    chandelier_dist_slow_mult_longs: float | None = None,
    chandelier_vol_ratio_mult_longs: float | None = None,
    chandelier_dist_fast_mult_longs: float | None = None,
    chandelier_crossover_mult_longs: float | None = None,
    entry_price_dist_from_fast_sma_pct: float | None = None,
    crossover_cooldown_minutes: float | None = None,
) -> None:
    """Run backtest with given params and date range, save trades to CSV. Logic matches 4h_grid_test."""
    backtest_path = BACKTEST_DATA_PATH if BACKTEST_DATA_PATH.exists() else DATA_PATH
    print(f"Loading backtest data from {backtest_path}...")
    df_backtest = load_backtest_data(start_date=start_date, end_date=end_date)
    print(f"  {len(df_backtest)} bars from {df_backtest['open_time'].min()} to {df_backtest['open_time'].max()}")
    if start_date or end_date:
        print(f"  Date filter: {start_date or '(none)'} to {end_date or '(none)'}")

    print(f"\nRunning backtest: fast_4h={fast_4h}, slow_4h={slow_4h}, sl_pct={sl_pct}, tp_pct={tp_pct}")
    if sl_pct_off_fast_sma is not None:
        print(f"  sl_pct_off_fast_sma={sl_pct_off_fast_sma}")
    if sl_pct_off_entry is not None:
        print(f"  sl_pct_off_entry={sl_pct_off_entry}")
    if breakeven_trigger_pct is not None:
        print(f"  breakeven_trigger_pct={breakeven_trigger_pct}")
    if chandelier_adx_multiplier_longs is not None:
        print(f"  chandelier_adx_multiplier_longs={chandelier_adx_multiplier_longs}")
    if chandelier_range_position_multiplier_shorts is not None:
        print(f"  chandelier_range_position_multiplier_shorts={chandelier_range_position_multiplier_shorts}")
    trades = run_backtest(
        df_backtest, fast_4h, slow_4h,
        sl_pct=sl_pct, tp_pct=tp_pct,
        sl_pct_off_fast_sma=sl_pct_off_fast_sma,
        sl_pct_off_entry=sl_pct_off_entry,
        breakeven_trigger_pct=breakeven_trigger_pct,
        chandelier_adx_multiplier_longs=chandelier_adx_multiplier_longs,
        chandelier_range_position_multiplier_shorts=chandelier_range_position_multiplier_shorts,
        chandelier_rsi_mult_shorts=chandelier_rsi_mult_shorts,
        chandelier_dist_slow_mult_longs=chandelier_dist_slow_mult_longs,
        chandelier_vol_ratio_mult_longs=chandelier_vol_ratio_mult_longs,
        chandelier_dist_fast_mult_longs=chandelier_dist_fast_mult_longs,
        chandelier_crossover_mult_longs=chandelier_crossover_mult_longs,
        entry_price_dist_from_fast_sma_pct=entry_price_dist_from_fast_sma_pct,
        crossover_cooldown_minutes=crossover_cooldown_minutes,
    )
    print(f"  {len(trades)} trades")

    if not trades:
        print("No trades. Nothing to save.")
        return

    # Indicators: use 15m data (same SMA as backtest for consistency)
    if backtest_path.samefile(DATA_PATH):
        df_15m = df_backtest
    else:
        print(f"Loading 15m data for indicators from {DATA_PATH}...")
        df_15m = load_15m_data(start_date=start_date, end_date=end_date)
    df_indicators = compute_indicators_at_entry(df_15m, fast_4h=fast_4h, slow_4h=slow_4h)

    rows = []
    for t in trades:
        ind_entry = get_indicators_for_trade(t["entry_time"], df_indicators, prefix="at_entry_")
        ind_exit = get_indicators_for_trade(t["exit_time"], df_indicators, prefix="at_exit_")
        rows.append(trade_to_double_down_format(t, indicators_at_entry=ind_entry, indicators_at_exit=ind_exit))
    results_df = pd.DataFrame(rows)

    total_trades = len(results_df)
    num_wins = (results_df["net_pnl"] > 0).sum()
    win_rate = num_wins / total_trades * 100 if total_trades else 0
    total_net = results_df["net_pnl"].sum()
    avg_net_pnl = total_net / total_trades if total_trades else float("nan")
    avg_return_pct = (total_net / total_trades / TRADE_NOTIONAL) * 100 if total_trades else 0
    cumulative_return_pct = (total_net / TRADE_NOTIONAL) * 100
    max_open = _max_open_positions(trades)

    # Add grid test variables as columns (same names as 4h_grid_test output)
    grid_vars = {
        "fast_sma_4h": fast_4h,
        "slow_sma_4h": slow_4h,
        "sl_pct": sl_pct,
        "tp_pct": tp_pct,
        "n_trades": total_trades,
        "win_rate": win_rate,
        "total_net_pnl": total_net,
        "avg_net_pnl": avg_net_pnl,
        "max_open": max_open,
        "ch_pct": sl_pct,
        "be_pct": breakeven_trigger_pct,
        "rsi_m_sh": chandelier_rsi_mult_shorts,
        "dslow_m": chandelier_dist_slow_mult_longs,
        "dfast_m": chandelier_dist_fast_mult_longs,
        "cross_m": chandelier_crossover_mult_longs,
        "entry_dist_fast": entry_price_dist_from_fast_sma_pct,
        "adx_m": chandelier_adx_multiplier_longs,
        "vol_m": chandelier_vol_ratio_mult_longs,
        "cooldown_m": crossover_cooldown_minutes,
        "sl_fsma": sl_pct_off_fast_sma,
    }
    for col, val in grid_vars.items():
        results_df[col] = val

    print("\n" + "=" * 60)
    print("4H GRID SINGLE COMBO - TRADE DETAILS")
    print("=" * 60)
    combo_desc = f"fast_4h={fast_4h}, slow_4h={slow_4h}, sl_pct={sl_pct}"
    if chandelier_adx_multiplier_longs is not None:
        combo_desc += f", chandelier_adx_multiplier_longs={chandelier_adx_multiplier_longs}"
    if chandelier_range_position_multiplier_shorts is not None:
        combo_desc += f", chandelier_range_position_multiplier_shorts={chandelier_range_position_multiplier_shorts}"
    print(f"Combo: {combo_desc}")
    print(f"Total Trades: {total_trades}")
    print(f"Win Rate: {win_rate:.1f}%")
    print(f"Total Net PNL: ${total_net:,.2f}")
    print(f"Avg Return per Trade (% of notional): {avg_return_pct:.2f}%")
    print(f"Cumulative Return (total PNL as % of notional): {cumulative_return_pct:.2f}%")
    print("=" * 60)

    results_df.to_csv(output_path, index=False)
    print(f"\nTrades saved to {output_path}")


def main():
    """Always use CONFIG (hardcoded) with optional CLI overrides."""
    args = _parse_args()
    run_and_save(
        fast_4h=args.fast,
        slow_4h=args.slow,
        sl_pct=args.sl_pct,
        tp_pct=args.tp_pct,
        start_date=args.start,
        end_date=args.end,
        output_path=args.output or OUTPUT_CSV,
        sl_pct_off_fast_sma=SL_PCT_OFF_FAST_SMA,
        sl_pct_off_entry=SL_PCT_OFF_ENTRY,
        breakeven_trigger_pct=BREAKEVEN_TRIGGER_PCT,
        chandelier_adx_multiplier_longs=args.chandelier_adx_longs,
        chandelier_range_position_multiplier_shorts=args.chandelier_range_pos_shorts,
        chandelier_rsi_mult_shorts=getattr(sys.modules[__name__], "CHANDELIER_RSI_MULT_SHORTS", None),
        chandelier_dist_slow_mult_longs=getattr(sys.modules[__name__], "CHANDELIER_DIST_SLOW_MULT_LONGS", None),
        chandelier_vol_ratio_mult_longs=getattr(sys.modules[__name__], "CHANDELIER_VOL_RATIO_MULT_LONGS", None),
        chandelier_dist_fast_mult_longs=getattr(sys.modules[__name__], "CHANDELIER_DIST_FAST_MULT_LONGS", None),
        chandelier_crossover_mult_longs=getattr(sys.modules[__name__], "CHANDELIER_CROSSOVER_MULT_LONGS", None),
        entry_price_dist_from_fast_sma_pct=getattr(sys.modules[__name__], "ENTRY_PRICE_DIST_FROM_FAST_SMA_PCT", None),
        crossover_cooldown_minutes=getattr(sys.modules[__name__], "CROSSOVER_COOLDOWN_MINUTES", None),
    )


def _parse_args():
    import argparse

    parser = argparse.ArgumentParser(
        description="Run 4h backtest with CONFIG params (or override with -f/-s/--sl-pct)"
    )
    parser.add_argument(
        "--fast", "-f", type=int, default=None,
        help=f"Fast SMA period (4h bars). Default: CONFIG FAST_SMA_4H={FAST_SMA_4H}",
    )
    parser.add_argument(
        "--slow", "-s", type=int, default=None,
        help=f"Slow SMA period (4h bars). Default: CONFIG SLOW_SMA_4H={SLOW_SMA_4H}",
    )
    parser.add_argument(
        "--sl-pct", type=float, default=None,
        help=f"Chandelier trail %% (e.g. 0.10 = 10%%). Default: CONFIG CHANDELIER_PCT={CHANDELIER_PCT}",
    )
    parser.add_argument(
        "--tp-pct", type=float, default=None,
        help="Take profit %% (ratchet mode only). Default: CONFIG TP_PCT",
    )
    parser.add_argument(
        "--start",
        help="Start date (YYYY-MM-DD). Filters data to this date and later.",
    )
    parser.add_argument(
        "--end",
        help="End date (YYYY-MM-DD). Filters data to this date and earlier.",
    )
    parser.add_argument(
        "--output", "-o", type=Path, default=None,
        help="Output CSV path",
    )
    parser.add_argument(
        "--chandelier-adx-longs", type=float, default=None,
        help="ADX multiplier for long Chandelier (None = off). Default: CONFIG CHANDELIER_ADX_MULTIPLIER_LONGS",
    )
    parser.add_argument(
        "--chandelier-range-pos-shorts", type=float, default=None,
        help="Range-position multiplier for short Chandelier (None = off). Default: CONFIG CHANDELIER_RANGE_POSITION_MULTIPLIER_SHORTS",
    )
    args = parser.parse_args()

    # Default to CONFIG when CLI not provided
    args.fast = args.fast if args.fast is not None else FAST_SMA_4H
    args.slow = args.slow if args.slow is not None else SLOW_SMA_4H
    args.sl_pct = args.sl_pct if args.sl_pct is not None else CHANDELIER_PCT
    args.tp_pct = args.tp_pct if args.tp_pct is not None else getattr(sys.modules[__name__], "TP_PCT", 0.0)
    args.chandelier_adx_longs = args.chandelier_adx_longs if args.chandelier_adx_longs is not None else getattr(sys.modules[__name__], "CHANDELIER_ADX_MULTIPLIER_LONGS", None)
    args.chandelier_range_pos_shorts = args.chandelier_range_pos_shorts if args.chandelier_range_pos_shorts is not None else getattr(sys.modules[__name__], "CHANDELIER_RANGE_POSITION_MULTIPLIER_SHORTS", None)
    if args.fast >= args.slow:
        parser.error("--fast must be less than --slow")

    return args


if __name__ == "__main__":
    main()
