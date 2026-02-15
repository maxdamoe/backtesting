"""
Visualization module for backtest results.
Creates interactive lightweight-charts (TradingView style) with trade markers, SMA lines, and TP/SL levels.
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional
import signal
import atexit

try:
    from lightweight_charts import Chart
except ImportError:
    raise ImportError(
        "lightweight-charts package not found. Install with: pip install lightweight-charts"
    )


def calculate_sma(close: pd.Series, period: int) -> pd.Series:
    """
    Calculate Simple Moving Average.
    
    Args:
        close: Series of closing prices with datetime index
        period: Period for SMA calculation
    
    Returns:
        Series of SMA values
    """
    return close.rolling(window=period).mean()


def load_backtest_results(results_csv_path: str) -> pd.DataFrame:
    """
    Load backtest results from CSV file.
    
    Args:
        results_csv_path: Path to backtest results CSV
    
    Returns:
        DataFrame with backtest results
    """
    if not os.path.exists(results_csv_path):
        raise FileNotFoundError(f"Backtest results file not found: {results_csv_path}")
    
    df = pd.read_csv(results_csv_path)
    
    # Parse datetime columns
    datetime_cols = ['entry_time', 'exit_time', 'crossover_time']
    for col in datetime_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    
    # Sort by entry time
    df = df.sort_values('entry_time').reset_index(drop=True)
    
    return df


def load_price_data(price_data_path: str, start_date: Optional[pd.Timestamp] = None, 
                    end_date: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """
    Load price data from parquet file.
    
    Args:
        price_data_path: Path to price data parquet file
        start_date: Optional start date to filter data
        end_date: Optional end date to filter data (with buffer)
    
    Returns:
        DataFrame with OHLC data and datetime index
    """
    if not os.path.exists(price_data_path):
        raise FileNotFoundError(f"Price data file not found: {price_data_path}")
    
    df = pd.read_parquet(price_data_path)
    
    # Handle timestamp index
    if not pd.api.types.is_datetime64_any_dtype(df.index):
        time_col = "open_time" if "open_time" in df.columns else ("date" if "date" in df.columns else None)
        if time_col is not None:
            df["open_time"] = pd.to_datetime(df[time_col])
            df.set_index("open_time", inplace=True)
        else:
            raise ValueError("DataFrame must have 'open_time' or 'date' column or datetime index")
    
    # Ensure required columns exist
    required_cols = ['open', 'high', 'low', 'close']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"DataFrame missing required columns: {missing_cols}")
    
    # Filter by date range if provided
    if start_date is not None:
        df = df[df.index >= start_date]
    if end_date is not None:
        df = df[df.index <= end_date]
    
    # Select only OHLC columns
    ohlc_data = df[['open', 'high', 'low', 'close']].copy()
    
    return ohlc_data


def pandas_to_timestamp(pd_timestamp):
    """Convert pandas Timestamp to Unix timestamp (seconds for lightweight-charts).
    
    Note: lightweight-charts expects seconds (Unix timestamp), not milliseconds.
    The _df_datetime_format method converts datetime to seconds internally.
    """
    if isinstance(pd_timestamp, pd.Timestamp):
        return pd_timestamp  # Return as Timestamp - let lightweight-charts convert it
    return pd_timestamp


def validate_markers(all_markers: list, ohlc_data: pd.DataFrame, results_df: pd.DataFrame) -> dict:
    """
    Validate that all trade markers can be displayed on the chart.
    
    Checks:
    1. Each marker has a corresponding candle in the OHLC data
    2. All entries and exits from results_df have corresponding markers
    3. Marker timestamps are valid
    
    Args:
        all_markers: List of marker dictionaries
        ohlc_data: Full OHLC DataFrame with datetime index
        results_df: Full backtest results DataFrame
        
    Returns:
        Dictionary with validation results
    """
    validation_results = {
        'total_markers': len(all_markers),
        'total_trades': len(results_df),
        'expected_entry_markers': len(results_df),
        'expected_exit_markers': len(results_df),
        'expected_total_markers': len(results_df) * 2,  # entry + exit per trade
        'entry_markers_found': 0,
        'exit_markers_found': 0,
        'markers_with_matching_candle': 0,
        'markers_without_matching_candle': [],
        'missing_entry_markers': [],
        'missing_exit_markers': [],
        'is_valid': True,
        'issues': []
    }
    
    # Get candle timestamps as a set for fast lookup
    candle_times = set(ohlc_data.index)
    
    # Also create a time range for approximate matching (for 1m data, within same minute)
    candle_time_min = ohlc_data.index.min()
    candle_time_max = ohlc_data.index.max()
    
    # Track which entry/exit times have markers
    entry_times_with_markers = set()
    exit_times_with_markers = set()
    
    # Validate each marker
    for i, marker in enumerate(all_markers):
        marker_time = marker['time']
        marker_text = marker.get('text', '')
        
        # Determine if entry or exit based on text
        is_entry = 'Entry' in marker_text
        is_exit = 'Exit' in marker_text
        
        if is_entry:
            validation_results['entry_markers_found'] += 1
            entry_times_with_markers.add(marker_time)
        elif is_exit:
            validation_results['exit_markers_found'] += 1
            exit_times_with_markers.add(marker_time)
        
        # Check if marker time falls within candle data range
        if marker_time < candle_time_min or marker_time > candle_time_max:
            validation_results['markers_without_matching_candle'].append({
                'marker_index': i,
                'time': str(marker_time),
                'text': marker_text,
                'reason': f'Outside candle data range ({candle_time_min} to {candle_time_max})'
            })
            validation_results['is_valid'] = False
            continue
        
        # Check for exact timestamp match or closest candle
        if marker_time in candle_times:
            validation_results['markers_with_matching_candle'] += 1
        else:
            # Find closest candle within tolerance (e.g., same minute for 1m data)
            closest_idx = ohlc_data.index.get_indexer([marker_time], method='nearest')[0]
            closest_time = ohlc_data.index[closest_idx]
            time_diff = abs((marker_time - closest_time).total_seconds())
            
            if time_diff <= 60:  # Within 1 minute tolerance
                validation_results['markers_with_matching_candle'] += 1
            else:
                validation_results['markers_without_matching_candle'].append({
                    'marker_index': i,
                    'time': str(marker_time),
                    'text': marker_text,
                    'reason': f'No candle within 1 minute (closest: {closest_time}, diff: {time_diff:.0f}s)'
                })
    
    # Check for missing entry/exit markers using vectorized operations
    # Convert marker times to numpy arrays for fast comparison
    entry_marker_arr = np.array([t.value for t in entry_times_with_markers]) if entry_times_with_markers else np.array([])
    exit_marker_arr = np.array([t.value for t in exit_times_with_markers]) if exit_times_with_markers else np.array([])
    tolerance_ns = 60 * 1e9  # 60 seconds in nanoseconds
    
    trade_ids = results_df['crossover_index'].values if 'crossover_index' in results_df.columns else np.arange(len(results_df))
    entry_times = results_df['entry_time'].values
    exit_times = results_df['exit_time'].values
    
    for i, (trade_id, entry_time, exit_time) in enumerate(zip(trade_ids, entry_times, exit_times)):
        entry_ns = pd.Timestamp(entry_time).value
        exit_ns = pd.Timestamp(exit_time).value
        
        # Check entry marker (vectorized)
        if len(entry_marker_arr) == 0 or not np.any(np.abs(entry_marker_arr - entry_ns) <= tolerance_ns):
            validation_results['missing_entry_markers'].append({
                'trade_id': trade_id,
                'entry_time': str(entry_time),
                'expected': True,
                'found': False
            })
            validation_results['is_valid'] = False
        
        # Check exit marker (vectorized)
        if len(exit_marker_arr) == 0 or not np.any(np.abs(exit_marker_arr - exit_ns) <= tolerance_ns):
            validation_results['missing_exit_markers'].append({
                'trade_id': trade_id,
                'exit_time': str(exit_time),
                'expected': True,
                'found': False
            })
            validation_results['is_valid'] = False
    
    # Summary issues
    if validation_results['entry_markers_found'] != validation_results['expected_entry_markers']:
        validation_results['issues'].append(
            f"Entry marker count mismatch: found {validation_results['entry_markers_found']}, "
            f"expected {validation_results['expected_entry_markers']}"
        )
    
    if validation_results['exit_markers_found'] != validation_results['expected_exit_markers']:
        validation_results['issues'].append(
            f"Exit marker count mismatch: found {validation_results['exit_markers_found']}, "
            f"expected {validation_results['expected_exit_markers']}"
        )
    
    if validation_results['markers_without_matching_candle']:
        validation_results['issues'].append(
            f"{len(validation_results['markers_without_matching_candle'])} markers have no matching candle"
        )
    
    return validation_results


def print_validation_report(validation_results: dict):
    """Print a formatted validation report."""
    print("\n" + "="*60)
    print("MARKER VALIDATION REPORT")
    print("="*60)
    
    status = "✅ PASSED" if validation_results['is_valid'] else "❌ FAILED"
    print(f"\nStatus: {status}")
    
    print(f"\n📊 Marker Counts:")
    print(f"   Total trades: {validation_results['total_trades']}")
    print(f"   Expected markers: {validation_results['expected_total_markers']} ({validation_results['expected_entry_markers']} entries + {validation_results['expected_exit_markers']} exits)")
    print(f"   Total markers created: {validation_results['total_markers']}")
    print(f"   Entry markers found: {validation_results['entry_markers_found']}")
    print(f"   Exit markers found: {validation_results['exit_markers_found']}")
    print(f"   Markers with matching candle: {validation_results['markers_with_matching_candle']}")
    
    if validation_results['issues']:
        print(f"\n⚠️  Issues Found ({len(validation_results['issues'])}):")
        for issue in validation_results['issues']:
            print(f"   - {issue}")
    
    if validation_results['missing_entry_markers']:
        print(f"\n❌ Missing Entry Markers ({len(validation_results['missing_entry_markers'])}):")
        for missing in validation_results['missing_entry_markers'][:10]:  # Show first 10
            print(f"   - Trade #{missing['trade_id']} at {missing['entry_time']}")
        if len(validation_results['missing_entry_markers']) > 10:
            print(f"   ... and {len(validation_results['missing_entry_markers']) - 10} more")
    
    if validation_results['missing_exit_markers']:
        print(f"\n❌ Missing Exit Markers ({len(validation_results['missing_exit_markers'])}):")
        for missing in validation_results['missing_exit_markers'][:10]:  # Show first 10
            print(f"   - Trade #{missing['trade_id']} at {missing['exit_time']}")
        if len(validation_results['missing_exit_markers']) > 10:
            print(f"   ... and {len(validation_results['missing_exit_markers']) - 10} more")
    
    if validation_results['markers_without_matching_candle']:
        print(f"\n⚠️  Markers Without Matching Candle ({len(validation_results['markers_without_matching_candle'])}):")
        for marker_info in validation_results['markers_without_matching_candle'][:10]:  # Show first 10
            print(f"   - {marker_info['text']} at {marker_info['time']}")
            print(f"     Reason: {marker_info['reason']}")
        if len(validation_results['markers_without_matching_candle']) > 10:
            print(f"   ... and {len(validation_results['markers_without_matching_candle']) - 10} more")
    
    print("\n" + "="*60)
    return validation_results['is_valid']


def confirm_markers_set(chart, visible_markers: list, visible_candles_df: pd.DataFrame) -> dict:
    """
    Confirm that markers were successfully set on the chart.
    
    Args:
        chart: The lightweight-charts Chart object
        visible_markers: List of markers that should be visible
        visible_candles_df: DataFrame of visible candles
        
    Returns:
        Dictionary with confirmation results
    """
    # Count entry/exit markers efficiently using sum with generator
    marker_texts = [m.get('text', '') for m in visible_markers]
    entry_count = sum(1 for t in marker_texts if 'Entry' in t)
    exit_count = sum(1 for t in marker_texts if 'Exit' in t)
    
    confirmation = {
        'markers_sent_to_chart': len(visible_markers),
        'candles_in_view': len(visible_candles_df),
        'entry_markers_sent': entry_count,
        'exit_markers_sent': exit_count,
        'time_range': None,
        'all_marker_times_in_candle_range': True,
        'markers_outside_range': []
    }
    
    if len(visible_candles_df) > 0 and visible_markers:
        candle_min_time = visible_candles_df['time'].min()
        candle_max_time = visible_candles_df['time'].max()
        confirmation['time_range'] = f"{candle_min_time} to {candle_max_time}"
        
        # Vectorized check for markers outside range
        marker_times = [m['time'] for m in visible_markers]
        outside_mask = [(t < candle_min_time or t > candle_max_time) for t in marker_times]
        
        if any(outside_mask):
            confirmation['all_marker_times_in_candle_range'] = False
            confirmation['markers_outside_range'] = [
                {'time': str(visible_markers[i]['time']), 'text': marker_texts[i]}
                for i, is_outside in enumerate(outside_mask) if is_outside
            ]
    
    return confirmation


def print_confirmation_report(confirmation: dict):
    """Print a formatted confirmation report."""
    print("\n" + "-"*50)
    print("MARKERS SET CONFIRMATION")
    print("-"*50)
    print(f"   Candles in view: {confirmation['candles_in_view']}")
    print(f"   Candle time range: {confirmation['time_range']}")
    print(f"   Markers sent to chart: {confirmation['markers_sent_to_chart']}")
    print(f"     - Entry markers: {confirmation['entry_markers_sent']}")
    print(f"     - Exit markers: {confirmation['exit_markers_sent']}")
    
    if confirmation['all_marker_times_in_candle_range']:
        print(f"   ✅ All marker times are within candle data range")
    else:
        print(f"   ⚠️  Some markers are outside candle data range:")
        for marker_info in confirmation['markers_outside_range'][:5]:
            print(f"      - {marker_info['text']} at {marker_info['time']}")
        if len(confirmation['markers_outside_range']) > 5:
            print(f"      ... and {len(confirmation['markers_outside_range']) - 5} more")
    
    print("-"*50)


def get_visible_candle_range(ohlc_data: pd.DataFrame, start_date: pd.Timestamp, 
                            end_date: pd.Timestamp, buffer_days: int = 5) -> pd.DataFrame:
    """Get candles for visible range plus buffer.
    
    Args:
        ohlc_data: Full OHLC DataFrame with datetime index
        start_date: Start of visible time range
        end_date: End of visible time range
        buffer_days: Number of days to add as buffer on each side
    
    Returns:
        Filtered DataFrame with candles for visible range + buffer
    """
    buffer_td = pd.Timedelta(days=buffer_days)
    load_start = start_date - buffer_td
    load_end = end_date + buffer_td
    # Use loc for efficient slicing on sorted datetime index
    return ohlc_data.loc[load_start:load_end]


class ViewportManager:
    """Manages chart viewport and lazy data loading for performance optimization."""
    
    def __init__(self, chart, ohlc_data: pd.DataFrame, all_markers: list, 
                 fast_sma: pd.Series, slow_sma: pd.Series, results_df: pd.DataFrame,
                 buffer_days: int = 5, initial_days: int = 5):
        """Initialize ViewportManager.
        
        Args:
            chart: lightweight-charts Chart object
            ohlc_data: Full OHLC DataFrame with datetime index
            all_markers: List of all marker dictionaries
            fast_sma: Full fast SMA Series with datetime index
            slow_sma: Full slow SMA Series with datetime index
            results_df: Full backtest results DataFrame
            buffer_days: Number of days buffer on each side of visible range
            initial_days: Number of days to show initially
        """
        self.chart = chart
        self.full_ohlc_data = ohlc_data
        self.all_markers = all_markers
        self.full_fast_sma = fast_sma
        self.full_slow_sma = slow_sma
        self.results_df = results_df
        self.buffer_days = buffer_days
        self.initial_days = initial_days
        
        # Viewport state
        self.current_start = None
        self.current_end = None
        self.loaded_start = None
        self.loaded_end = None
        
        # Chart series references (will be set after creation)
        self.fast_sma_line = None
        self.slow_sma_line = None
        self.tp_series = None
        self.sl_series = None
        self.connection_lines = []
        
        # Track if we need to update chart
        self._update_pending = False
        self.show_connection_lines = False
        self.connection_lines = []  # Track connection line series
        self._data_set = False  # Track if data has been set on chart
        self._candles_set = False  # Track if candlestick data has been set (prevent clearing)
        
    def set_initial_viewport(self, max_date: pd.Timestamp):
        """Set initial viewport to last N days."""
        self.current_end = max_date
        self.current_start = max_date - pd.Timedelta(days=self.initial_days)
        self.update_viewport()
        
    def set_viewport(self, start_date: pd.Timestamp, end_date: pd.Timestamp):
        """Set viewport to specified date range."""
        self.current_start = start_date
        self.current_end = end_date
        self.update_viewport()
        
    def update_viewport(self):
        """Update chart with data for current viewport + buffer."""
        if self.current_start is None or self.current_end is None:
            return
        
        # CRITICAL: If candles are already set, don't update viewport automatically
        # This prevents clearing the candlestick data
        if self._candles_set:
            print(f"  ⏸️  Candlestick data already set - skipping viewport update to preserve data")
            print(f"  ℹ️  To update viewport, explicitly call set_viewport() with new range")
            return
        
        # Prevent concurrent updates
        if self._update_pending:
            print(f"  ⏸️  Update already in progress, skipping...")
            return
            
        self._update_pending = True
        try:
            # Calculate load range with buffer
            buffer_td = pd.Timedelta(days=self.buffer_days)
            load_start = self.current_start - buffer_td
            load_end = self.current_end + buffer_td
            
            # Only update if viewport has changed significantly (avoid redundant updates)
            # But always update on first call (when loaded_start/loaded_end are None)
            if (self.loaded_start is not None and self.loaded_end is not None):
                # Check if the new range is significantly different (more than 1 day)
                # or if it extends beyond current loaded range
                buffer_td_check = pd.Timedelta(days=1)
                if (load_start >= self.loaded_start - buffer_td_check and 
                    load_end <= self.loaded_end + buffer_td_check and
                    load_start >= self.loaded_start and 
                    load_end <= self.loaded_end):
                    # Current loaded range already covers the needed range, no update needed
                    self._update_pending = False
                    return
            
            print(f"  Updating viewport: {self.current_start.date()} to {self.current_end.date()}")
            print(f"  Loading data: {load_start.date()} to {load_end.date()}")
            
            # Filter candles
            visible_candles = get_visible_candle_range(
                self.full_ohlc_data, self.current_start, self.current_end, self.buffer_days
            )
            
            if len(visible_candles) == 0:
                print(f"  ⚠️  WARNING: No candles found in filtered range!")
                print(f"     Full data range: {self.full_ohlc_data.index[0]} to {self.full_ohlc_data.index[-1]}")
                print(f"     Requested range: {load_start} to {load_end}")
                self._update_pending = False
                return
            else:
                print(f"  ✅ Loaded {len(visible_candles):,} candles for viewport")
            
            # Filter markers
            visible_markers = self._filter_markers(load_start, load_end)
            
            # Filter SMA lines
            visible_fast_sma = self._filter_sma(self.full_fast_sma, load_start, load_end)
            visible_slow_sma = self._filter_sma(self.full_slow_sma, load_start, load_end)
            
            # Filter trades for TP/SL and connection lines
            visible_trades = self._filter_trades(load_start, load_end)
            
            # Update chart
            self._update_chart(visible_candles, visible_markers, visible_fast_sma, 
                              visible_slow_sma, visible_trades)
            
            # Update loaded range
            self.loaded_start = load_start
            self.loaded_end = load_end
        finally:
            self._update_pending = False
        
    def _filter_markers(self, start: pd.Timestamp, end: pd.Timestamp) -> list:
        """Filter markers within time range."""
        filtered = []
        for m in self.all_markers:
            marker_time = m['time']
            if start <= marker_time <= end:
                filtered.append(m)
        return filtered
    
    def _filter_sma(self, sma_series: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
        """Filter SMA values within time range."""
        mask = (sma_series.index >= start) & (sma_series.index <= end)
        return sma_series[mask]
    
    def _filter_trades(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Filter trades that intersect with the time range."""
        # Include trades where entry or exit falls within range, or trade spans the range
        entry = self.results_df['entry_time'].values
        exit_t = self.results_df['exit_time'].values
        mask = (
            ((entry >= start) & (entry <= end)) |
            ((exit_t >= start) & (exit_t <= end)) |
            ((entry <= start) & (exit_t >= end))
        )
        return self.results_df.loc[mask]
    
    def _update_chart(self, visible_candles: pd.DataFrame, visible_markers: list,
                     visible_fast_sma: pd.Series, visible_slow_sma: pd.Series,
                     visible_trades: pd.DataFrame):
        """Update chart with filtered data."""
        # Check if we have data
        if len(visible_candles) == 0:
            print(f"  ⚠️  WARNING: visible_candles is empty, skipping chart update")
            return
        
        # Convert candles to DataFrame format efficiently
        # Create DataFrame directly with required columns
        candle_df = pd.DataFrame({
            'time': visible_candles.index,
            'open': visible_candles['open'].values,
            'high': visible_candles['high'].values,
            'low': visible_candles['low'].values,
            'close': visible_candles['close'].values
        })
        
        # IMPORTANT: Set candlestick data LAST to prevent it from being cleared
        # Set all other series first (markers, lines), then set candlestick data at the very end
        
        # Update markers FIRST (before setting candlestick data)
        if visible_markers and hasattr(self.chart, 'marker_list'):
            # Only clear markers if we've already set data before
            if self._data_set and hasattr(self.chart, 'clear_markers'):
                try:
                    self.chart.clear_markers()
                except:
                    pass  # Ignore errors if markers don't exist
            # Add new markers
            try:
                self.chart.marker_list(visible_markers)
                print(f"  ✅ Set {len(visible_markers):,} markers on chart")
            except Exception as e:
                print(f"  ⚠️  Warning: Error setting markers: {e}")
        
        # Update SMA lines BEFORE setting candlestick data (vectorized)
        if self.fast_sma_line is not None:
            valid_fast = visible_fast_sma.dropna()
            if len(valid_fast) > 0:
                fast_sma_df = pd.DataFrame({'time': valid_fast.index, 'value': valid_fast.values})
                self.fast_sma_line.set(fast_sma_df)
                print(f"  ✅ Set {len(fast_sma_df):,} fast SMA points")
        
        if self.slow_sma_line is not None:
            valid_slow = visible_slow_sma.dropna()
            if len(valid_slow) > 0:
                slow_sma_df = pd.DataFrame({'time': valid_slow.index, 'value': valid_slow.values})
                self.slow_sma_line.set(slow_sma_df)
                print(f"  ✅ Set {len(slow_sma_df):,} slow SMA points")
        
        # Store visible trades for TP/SL and connection lines
        self._visible_trades = visible_trades
        
        # Update TP/SL lines if enabled
        if self.tp_series is not None and self.sl_series is not None:
            self.update_tp_sl_lines(self.tp_series, self.sl_series)
        
        # Update connection lines if enabled
        if self.show_connection_lines:
            self._update_connection_lines()
        
        # CRITICAL: Only set candlestick data if it hasn't been set yet
        # Once candles are set, we should NOT call chart.set() again to prevent clearing
        if self._candles_set:
            print(f"  ⏸️  Candlestick data already set, skipping chart.set() to prevent clearing")
            print(f"  ℹ️  Markers and lines were updated above, candles remain unchanged")
            # Don't call chart.set() again - just return here
            return
        
        # CRITICAL: Set candlestick data LAST - do this after everything else is set up
        print(f"  🔥 FINAL STEP: Setting {len(candle_df):,} candles on chart")
        print(f"  Time range: {candle_df['time'].min()} to {candle_df['time'].max()}")
        
        # IMPORTANT: chart.set() replaces ALL candlestick data
        try:
            # Data is already sorted by datetime index, no need to sort again
            self.chart.set(candle_df)
            self._data_set = True
            self._candles_set = True  # Mark that candles have been set - LOCK IT
            
            print(f"  ✅✅✅ CHART DATA SET SUCCESSFULLY - {len(candle_df):,} candles")
            print(f"  🔒🔒🔒 Candlestick data is NOW LOCKED")
            
        except Exception as e:
            print(f"  ❌❌❌ CRITICAL ERROR setting chart data: {e}")
            import traceback
            traceback.print_exc()
            return
        
    def update_tp_sl_lines(self, tp_series, sl_series):
        """Update TP/SL lines based on visible trades."""
        if tp_series is None or sl_series is None:
            return
            
        if not hasattr(self, '_visible_trades') or len(self._visible_trades) == 0:
            return
            
        # Vectorized TP/SL line data creation
        trades = self._visible_trades
        n = len(trades)
        
        # Pre-allocate arrays for efficiency (3 points per trade: start, end, break)
        tp_times = np.empty(n * 3, dtype=object)
        tp_values = np.empty(n * 3, dtype=object)
        sl_times = np.empty(n * 3, dtype=object)
        sl_values = np.empty(n * 3, dtype=object)
        
        entry_times = trades['entry_time'].values
        exit_times = trades['exit_time'].values
        tp_prices = trades['take_profit_price'].values
        sl_prices = trades['stop_loss_price'].values
        
        for i in range(n):
            base = i * 3
            tp_times[base] = entry_times[i]
            tp_times[base + 1] = exit_times[i]
            tp_times[base + 2] = exit_times[i]
            tp_values[base] = float(tp_prices[i])
            tp_values[base + 1] = float(tp_prices[i])
            tp_values[base + 2] = None
            
            sl_times[base] = entry_times[i]
            sl_times[base + 1] = exit_times[i]
            sl_times[base + 2] = exit_times[i]
            sl_values[base] = float(sl_prices[i])
            sl_values[base + 1] = float(sl_prices[i])
            sl_values[base + 2] = None
        
        # Create DataFrames and set
        tp_df = pd.DataFrame({'time': tp_times, 'value': tp_values})
        tp_series.set(tp_df)
        sl_df = pd.DataFrame({'time': sl_times, 'value': sl_values})
        sl_series.set(sl_df)
    
    def _update_connection_lines(self):
        """Update connection lines based on visible trades."""
        # CRITICAL: Don't update connection lines if candles aren't set yet
        # This could interfere with the initial chart setup
        if not self._candles_set:
            print(f"  ⏸️  Skipping connection lines update - candles not yet set")
            return
            
        if not hasattr(self, '_visible_trades') or not self.show_connection_lines:
            return
        
        # Clear existing connection lines
        for line in self.connection_lines:
            try:
                # Try to hide the line series if possible
                if hasattr(line, 'hide'):
                    line.hide()
            except:
                pass
        self.connection_lines.clear()
        
        # Create new connection lines for visible trades
        for idx, trade in self._visible_trades.iterrows():
            is_win = trade['net_pnl'] > 0
            line_color = '#4caf50' if is_win else '#f44336'
            
            try:
                connection_line = self.chart.create_line(
                    color=line_color,
                    width=1
                )
            except Exception as e:
                print(f"  ⚠️  Warning: Error creating connection line: {e}")
                continue
            
            entry_ts = trade['entry_time']
            exit_ts = trade['exit_time']
            
            connection_data = [
                {'time': entry_ts, 'value': float(trade['entry_price'])},
                {'time': exit_ts, 'value': float(trade['exit_price'])}
            ]
            connection_df = pd.DataFrame(connection_data)
            connection_line.set(connection_df)
            self.connection_lines.append(connection_line)


def visualize_backtest_results(
    results_csv_path: str,
    price_data_path: str,
    output_path: Optional[str] = None,
    fast_period: int = 22,
    slow_period: int = 51,
    show_tp_sl_lines: bool = False,
    show_connection_lines: bool = False
) -> Chart:
    """
    Visualize backtest results on a price chart with candlesticks, SMA lines, and trade markers.
    
    Args:
        results_csv_path: Path to backtest results CSV file
        price_data_path: Path to price data parquet file
        output_path: Optional path to save HTML file. If None, opens in browser.
        fast_period: Fast SMA period (default: 22)
        slow_period: Slow SMA period (default: 51)
        show_tp_sl_lines: Whether to show TP/SL lines (default: False for performance)
        show_connection_lines: Whether to show connection lines between entry/exit (default: False)
    
    Returns:
        lightweight_charts Chart object
    """
    print("="*80)
    print("VISUALIZING BACKTEST RESULTS")
    print("="*80)
    
    # Load backtest results
    print(f"\nLoading backtest results from: {results_csv_path}")
    results_df = load_backtest_results(results_csv_path)
    
    if len(results_df) == 0:
        raise ValueError("No trades found in backtest results CSV")
    
    print(f"Loaded {len(results_df):,} trades")
    print(f"Trade date range: {results_df['entry_time'].min()} to {results_df['exit_time'].max()}")
    
    # Determine date range for price data (with buffer)
    min_date = results_df['entry_time'].min()
    max_date = results_df['exit_time'].max()
    buffer_days = 7  # Buffer for better visualization context
    max_date_with_buffer = max_date + pd.Timedelta(days=buffer_days)
    
    # Load price data (full dataset - needed for SMA calculation and viewport filtering)
    print(f"\nLoading price data from: {price_data_path}")
    ohlc_data = load_price_data(price_data_path, start_date=min_date, end_date=max_date_with_buffer)
    
    if len(ohlc_data) == 0:
        raise ValueError(f"No price data found in the specified date range ({min_date} to {max_date_with_buffer})")
    
    print(f"Loaded {len(ohlc_data):,} candles (full dataset for lazy loading)")
    print(f"Price data range: {ohlc_data.index[0]} to {ohlc_data.index[-1]}")
    
    # Calculate SMA values (on full dataset for accuracy)
    print(f"\nCalculating SMAs...")
    print(f"  Fast SMA: {fast_period} periods")
    print(f"  Slow SMA: {slow_period} periods")
    close_prices = ohlc_data['close']
    fast_sma = calculate_sma(close_prices, fast_period)
    slow_sma = calculate_sma(close_prices, slow_period)
    
    # Create chart
    print("\nCreating chart...")
    chart = Chart(width=1400, height=800)
    
    # Prepare trade markers (all markers - will be filtered by ViewportManager)
    print("Preparing trade markers...")
    
    # Count winning/losing/3-cross exits for display
    winning_trades = results_df[results_df['net_pnl'] > 0]
    losing_trades = results_df[results_df['net_pnl'] <= 0]
    
    # Count 3-cross exits if exit_reason column exists
    three_cross_exits = pd.DataFrame()
    if 'exit_reason' in results_df.columns:
        three_cross_exits = results_df[results_df['exit_reason'].isin(['three_crosses_90min', 'three_cross_tight_tp'])]
        if len(three_cross_exits) > 0:
            print(f"  Found {len(three_cross_exits):,} trades exited via 3-cross rule (will be shown in light blue)")
    
    # Count double_down trades if trade_type column exists
    double_down_trades = pd.DataFrame()
    if 'trade_type' in results_df.columns:
        double_down_trades = results_df[results_df['trade_type'] == 'double_down']
        if len(double_down_trades) > 0:
            print(f"  Found {len(double_down_trades):,} double-down trades (will be shown in pink)")
    
    # Build PAIRED markers - ensure every trade has BOTH entry and exit
    # Store markers in separate lists first, then combine
    entry_markers = []
    exit_markers = []
    
    for idx, row in results_df.iterrows():
        trade_num = row['crossover_index'] if 'crossover_index' in row else idx
        win = row['net_pnl'] > 0
        pnl = row['net_pnl']
        entry_time = row['entry_time']  # pandas Timestamp
        exit_time = row['exit_time']    # pandas Timestamp
        exit_reason = row.get('exit_reason', '') if 'exit_reason' in row else ''
        trade_type = row.get('trade_type', '') if 'trade_type' in row else ''
        
        # Validate times are valid pandas Timestamps
        if not isinstance(entry_time, pd.Timestamp):
            entry_time = pd.Timestamp(entry_time)
        if not isinstance(exit_time, pd.Timestamp):
            exit_time = pd.Timestamp(exit_time)
        
        # Determine marker colors based on trade type and exit reason
        # Pink for double_down trades, light blue for 3-cross exits, green for wins, red for losses
        if trade_type == 'double_down':
            entry_color = '#ff1493'  # Neon pink (deep pink)
            exit_color = '#ff69b4'   # Hot pink
            exit_label = f"EXIT (Double Down) Trade #{trade_num}\nPNL: ${pnl:.2f}"
        elif exit_reason in ('three_crosses_90min', 'three_cross_tight_tp'):
            entry_color = '#03a9f4'  # Light blue
            exit_color = '#4fc3f7'   # Lighter blue
            exit_label = f"EXIT (3-Cross TP) Trade #{trade_num}\nPNL: ${pnl:.2f}"
        elif win:
            entry_color = '#4caf50'  # Green
            exit_color = '#81c784'   # Light green
            exit_label = f"EXIT Trade #{trade_num}\nPNL: ${pnl:.2f}"
        else:
            entry_color = '#f44336'  # Red
            exit_color = '#e57373'   # Light red
            exit_label = f"EXIT Trade #{trade_num}\nPNL: ${pnl:.2f}"
        
        # Entry marker
        entry_markers.append({
            'time': entry_time,
            'position': 'inside',
            'color': entry_color,
            'shape': 'circle',
            'text': f"ENTRY Trade #{trade_num}"
        })
        
        # Exit marker  
        exit_markers.append({
            'time': exit_time,
            'position': 'above',
            'color': exit_color,
            'shape': 'arrow_down',
            'text': exit_label
        })
    
    # CRITICAL: Verify paired markers
    print(f"\n  📊 MARKER PAIRING CHECK:")
    print(f"     Total trades: {len(results_df)}")
    print(f"     Entry markers created: {len(entry_markers)}")
    print(f"     Exit markers created: {len(exit_markers)}")
    
    if len(entry_markers) != len(results_df) or len(exit_markers) != len(results_df):
        print(f"     ❌ MISMATCH! Not all trades have paired markers!")
    else:
        print(f"     ✅ All {len(results_df)} trades have paired entry/exit markers")
    
    # Combine all markers and sort by time
    # lightweight-charts expects markers to be in chronological order
    all_markers = entry_markers + exit_markers
    all_markers.sort(key=lambda m: m['time'])
    
    print(f"\nPrepared {len(all_markers):,} markers total:")
    print(f"  - Entry markers: {len(entry_markers)}")
    print(f"  - Exit markers: {len(exit_markers)}")
    
    # Debug: Show first marker pair to verify structure
    if all_markers and len(all_markers) >= 2:
        print(f"  - First entry marker: time={all_markers[0]['time']}, text={all_markers[0]['text']}")
        print(f"  - First exit marker: time={all_markers[1]['time']}, text={all_markers[1]['text']}")
    
    # VALIDATION: Validate all markers before proceeding
    print("\n" + "="*60)
    print("VALIDATING TRADE MARKERS...")
    print("="*60)
    validation_results = validate_markers(all_markers, ohlc_data, results_df)
    print_validation_report(validation_results)
    
    if not validation_results['is_valid']:
        print("\n⚠️  WARNING: Some validation issues found. Proceeding anyway...")
    
    # Create ViewportManager for lazy loading
    print("\nSetting up lazy loading...")
    print(f"  Initial viewport: FIRST 10 days")
    print(f"  Buffer: 5 days on each side")
    viewport_manager = ViewportManager(
        chart=chart,
        ohlc_data=ohlc_data,
        all_markers=all_markers,
        fast_sma=fast_sma,
        slow_sma=slow_sma,
        results_df=results_df,
        buffer_days=5,
        initial_days=365
    )
    
    # CRITICAL: Set title and create line series FIRST, then set data
    print("Setting chart title...")
    try:
        # Build title with 3-cross count if applicable
        if len(three_cross_exits) > 0:
            title_text = f'Backtest: {len(results_df):,} Trades ({len(winning_trades):,}W {len(losing_trades):,}L {len(three_cross_exits):,} 3-Cross)'
        else:
            title_text = f'Backtest: {len(results_df):,} Trades ({len(winning_trades):,}W {len(losing_trades):,}L)'
        chart.topbar.textbox('title', title_text)
        print(f"  ✅ Chart title set")
    except Exception as e:
        print(f"  ⚠️  Warning: Could not set chart title: {e}")
    
    # CRITICAL: Create line series BEFORE setting candlestick data
    # This ensures they're properly registered with the chart
    print("Creating SMA line series...")
    fast_sma_line = chart.create_line(color='#ff9800', width=1.5)
    slow_sma_line = chart.create_line(color='#2196f3', width=1.5)
    print(f"  ✅ Created fast and slow SMA line series")
    
    # CRITICAL: Set initial candlestick data BEFORE showing the chart
    # lightweight-charts seems to work better when data is set before show()
    # Show FIRST 10 days of data to avoid overwhelming the system
    print("Setting initial candlestick data (FIRST 10 days + buffer)...")
    min_date = ohlc_data.index[0]
    initial_start = min_date
    initial_end = min_date + pd.Timedelta(days=365)
    
    # Calculate load range with buffer for SMA data (needed before setting candles)
    buffer_td = pd.Timedelta(days=5)
    load_start = initial_start - buffer_td
    load_end = initial_end + buffer_td
    
    # Get initial candle data
    initial_candles = get_visible_candle_range(
        ohlc_data, initial_start, initial_end, buffer_days=5
    )
    
    # Initialize variables that will be used in final summary
    visible_markers = []
    initial_candle_df = None
    
    if len(initial_candles) == 0:
        print(f"  ⚠️  WARNING: No candles found for initial viewport!")
    else:
        print(f"  ✅ Preparing {len(initial_candles):,} candles for initial viewport")
        # Convert to DataFrame format efficiently (no copy needed)
        initial_candle_df = pd.DataFrame({
            'time': initial_candles.index,
            'open': initial_candles['open'].values,
            'high': initial_candles['high'].values,
            'low': initial_candles['low'].values,
            'close': initial_candles['close'].values
        })
        
        # Data is already sorted by time index, no need to sort again
        if True:  # Always proceed since we have required columns
            
            # Set the candlestick data
            try:
                chart.set(initial_candle_df)
                viewport_manager._data_set = True
                viewport_manager._candles_set = True  # Mark candles as set
                print(f"  ✅✅✅ Initial {len(initial_candle_df):,} candles set on chart")
                print(f"  🔒 Candlestick data locked - will not be cleared by subsequent updates")
                
                # CRITICAL: Set markers AFTER candlestick data is loaded
                # Markers must be set after chart.set() because they attach to the candlestick series
                print("\nSetting trade markers...")
                # Set ALL markers on the chart (not filtered) - markers are lightweight
                # and will only display when their timestamp is visible on screen
                visible_markers = all_markers  # Use all markers, not filtered
                if visible_markers:
                    try:
                        chart.marker_list(visible_markers)
                        print(f"  ✅ Set {len(visible_markers):,} trade markers on chart (all markers)")
                        
                        # CONFIRMATION: Verify markers were set correctly
                        confirmation = confirm_markers_set(chart, visible_markers, initial_candle_df)
                        print_confirmation_report(confirmation)
                        
                    except Exception as e:
                        print(f"  ⚠️  Warning: Error setting markers: {e}")
                        import traceback
                        traceback.print_exc()
                else:
                    print(f"  ⚠️  WARNING: No markers in initial viewport range!")
                    print(f"     Viewport range: {load_start} to {load_end}")
                    print(f"     Total markers available: {len(all_markers)}")
                    if all_markers:
                        marker_times = [m['time'] for m in all_markers]
                        print(f"     Marker time range: {min(marker_times)} to {max(marker_times)}")
                        
                        # DIAGNOSTIC: Show why no markers are in range
                        print(f"\n  📊 DIAGNOSTIC: Analyzing marker time distribution...")
                        markers_before_range = sum(1 for m in all_markers if m['time'] < load_start)
                        markers_after_range = sum(1 for m in all_markers if m['time'] > load_end)
                        markers_in_range = sum(1 for m in all_markers if load_start <= m['time'] <= load_end)
                        print(f"     Markers before viewport: {markers_before_range}")
                        print(f"     Markers in viewport: {markers_in_range}")
                        print(f"     Markers after viewport: {markers_after_range}")
                
            except Exception as e:
                print(f"  ❌ Error setting initial candles: {e}")
                import traceback
                traceback.print_exc()
    
    # Now set SMA line data (lines already created, just need to set data)
    print("Setting SMA line data...")
    
    # Filter SMA data for visible range using boolean indexing
    sma_mask = (fast_sma.index >= load_start) & (fast_sma.index <= load_end)
    visible_fast_sma = fast_sma.loc[sma_mask]
    visible_slow_sma = slow_sma.loc[sma_mask]
    
    print(f"  Fast SMA range: {len(visible_fast_sma):,} points (from {visible_fast_sma.index[0] if len(visible_fast_sma) > 0 else 'N/A'} to {visible_fast_sma.index[-1] if len(visible_fast_sma) > 0 else 'N/A'})")
    print(f"  Slow SMA range: {len(visible_slow_sma):,} points (from {visible_slow_sma.index[0] if len(visible_slow_sma) > 0 else 'N/A'} to {visible_slow_sma.index[-1] if len(visible_slow_sma) > 0 else 'N/A'})")
    
    # Set fast SMA data (vectorized - no loop)
    valid_fast = visible_fast_sma.dropna()
    if len(valid_fast) > 0:
        fast_sma_df = pd.DataFrame({'time': valid_fast.index, 'value': valid_fast.values})
        fast_sma_line.set(fast_sma_df)
        print(f"  ✅ Set {len(fast_sma_df):,} fast SMA points on line")
        print(f"     Time range: {fast_sma_df['time'].min()} to {fast_sma_df['time'].max()}")
    else:
        print(f"  ⚠️  Warning: No fast SMA data found for range")
    
    # Set slow SMA data (vectorized - no loop)
    valid_slow = visible_slow_sma.dropna()
    if len(valid_slow) > 0:
        slow_sma_df = pd.DataFrame({'time': valid_slow.index, 'value': valid_slow.values})
        slow_sma_line.set(slow_sma_df)
        print(f"  ✅ Set {len(slow_sma_df):,} slow SMA points on line")
        print(f"     Time range: {slow_sma_df['time'].min()} to {slow_sma_df['time'].max()}")
    else:
        print(f"  ⚠️  Warning: No slow SMA data found for range")
    
    # Store references in viewport_manager (for potential future use, though we won't update)
    viewport_manager.fast_sma_line = fast_sma_line
    viewport_manager.slow_sma_line = slow_sma_line
    
    # Store initial date range for reference
    initial_viewport_end = initial_end
    
    # Add TP/SL lines if requested (filtered by viewport)
    if show_tp_sl_lines:
        print("Setting up TP/SL lines (viewport-filtered)...")
        
        # Create line series for TP and SL using create_line
        tp_series = chart.create_line(color='#66bb6a', width=1)
        sl_series = chart.create_line(color='#ef5350', width=1)
        viewport_manager.tp_series = tp_series
        viewport_manager.sl_series = sl_series
        
        # Update TP/SL lines based on initial viewport
        viewport_manager.update_tp_sl_lines(tp_series, sl_series)
    
    # Add connection lines if requested (filtered by viewport)
    if show_connection_lines:
        print("Setting up connection lines (viewport-filtered)...")
        # Connection lines will be handled by ViewportManager via visible_trades
        viewport_manager.show_connection_lines = True
        # Initial connection lines are created AFTER candles are set and locked
    
    # FINAL VALIDATION: Print summary of what should be displayed
    print("\n" + "="*80)
    print("FINAL DISPLAY SUMMARY")
    print("="*80)
    
    print(f"\n📈 Chart Data:")
    print(f"   Candles loaded: {len(initial_candles):,}")
    if initial_candle_df is not None and len(initial_candle_df) > 0:
        print(f"   Candle time range: {initial_candle_df['time'].min()} to {initial_candle_df['time'].max()}")
    else:
        print(f"   Candle time range: N/A (no candles loaded)")
    
    print(f"\n📍 Trades:")
    print(f"   Total trades: {len(results_df):,}")
    
    # Count entry and exit markers that were set (all markers now)
    entry_count = sum(1 for m in visible_markers if 'Entry' in m.get('text', ''))
    exit_count = sum(1 for m in visible_markers if 'Exit' in m.get('text', ''))
    
    print(f"\n🔖 Markers Set on Chart (ALL markers):")
    print(f"   Entry markers: {entry_count}")
    print(f"   Exit markers: {exit_count}")
    print(f"   Total markers: {len(visible_markers)}")
    
    # Verify expected vs actual (comparing against ALL trades now)
    expected_entries = len(results_df)
    expected_exits = len(results_df)
    
    if entry_count != expected_entries:
        print(f"\n   ⚠️  ENTRY MARKER MISMATCH: Expected {expected_entries}, Got {entry_count}")
        # Diagnose which entries are missing (vectorized)
        entry_marker_times = [m['time'] for m in visible_markers if 'Entry' in m.get('text', '')]
        if entry_marker_times and len(results_df) > 0:
            entry_marker_arr = np.array([t.value for t in entry_marker_times])
            tolerance_ns = 60 * 1e9
            for idx, trade in results_df.head(10).iterrows():  # Only show first 10
                trade_id = trade.get('crossover_index', idx)
                entry_ns = trade['entry_time'].value
                if not np.any(np.abs(entry_marker_arr - entry_ns) <= tolerance_ns):
                    print(f"      Missing entry marker for Trade #{trade_id} at {trade['entry_time']}")
    else:
        print(f"\n   ✅ Entry markers: {entry_count}/{expected_entries} (MATCH)")
    
    if exit_count != expected_exits:
        print(f"   ⚠️  EXIT MARKER MISMATCH: Expected {expected_exits}, Got {exit_count}")
        # Diagnose which exits are missing (vectorized)
        exit_marker_times = [m['time'] for m in visible_markers if 'Exit' in m.get('text', '')]
        if exit_marker_times and len(results_df) > 0:
            exit_marker_arr = np.array([t.value for t in exit_marker_times])
            tolerance_ns = 60 * 1e9
            for idx, trade in results_df.head(10).iterrows():  # Only show first 10
                trade_id = trade.get('crossover_index', idx)
                exit_ns = trade['exit_time'].value
                if not np.any(np.abs(exit_marker_arr - exit_ns) <= tolerance_ns):
                    print(f"      Missing exit marker for Trade #{trade_id} at {trade['exit_time']}")
    else:
        print(f"   ✅ Exit markers: {exit_count}/{expected_exits} (MATCH)")
    
    # If there are mismatches, provide helpful suggestions
    if entry_count != expected_entries or exit_count != expected_exits:
        print(f"\n   💡 SUGGESTION: Check if entry/exit times fall outside the candle data range.")
        print(f"      Current candle data range: {ohlc_data.index.min()} to {ohlc_data.index.max()}")
        print(f"      Trades entry range: {results_df['entry_time'].min()} to {results_df['entry_time'].max()}")
        print(f"      Trades exit range: {results_df['exit_time'].min()} to {results_df['exit_time'].max()}")
    
    print("\n" + "="*80)
    print("VISUALIZATION COMPLETE")
    print("="*80)
    
    if output_path:
        print(f"\n⚠️  Note: lightweight-charts-python creates interactive charts in a window, not static HTML files.")
        print(f"   Chart will open in a new interactive window.")
        print(f"   You can interact with it, take screenshots, and zoom/pan.")
        
        try:
            # Register cleanup handler for proper resource cleanup
            def cleanup_chart():
                try:
                    if chart.is_alive:
                        chart.exit()
                except:
                    pass
            
            atexit.register(cleanup_chart)
            
            # Handle SIGINT (Ctrl+C) gracefully
            def signal_handler(sig, frame):
                print("\n\nClosing chart window...")
                cleanup_chart()
                # Remove handler to allow normal exit
                signal.signal(signal.SIGINT, signal.SIG_DFL)
            
            signal.signal(signal.SIGINT, signal_handler)
            
            # CRITICAL: Show chart AFTER all data is set - do NOT update anything after this
            chart.show(block=False)
            
            print(f"   ✅ Chart opened in interactive window!")
            print(f"   🔒 Chart data is LOCKED - no updates will be made")
            print(f"   📊 All data (candles, markers, lines) set BEFORE show()")
            print(f"   Tip: Use the window controls to interact with the chart.")
            print(f"   Window will stay open - press Ctrl+C to exit.")
            
            # Keep the script running to maintain the window
            # CRITICAL: Do NOT call any chart update methods in this loop
            import time as time_module
            try:
                while chart.is_alive:
                    time_module.sleep(0.1)
                    # IMPORTANT: DO NOT call update_viewport() or any chart update methods here
                    # This would clear the existing data! Just keep the window alive.
            except KeyboardInterrupt:
                print("\n\nClosing chart window...")
                cleanup_chart()
            finally:
                # Ensure cleanup happens even on normal exit
                cleanup_chart()
                # Unregister atexit handler to avoid double cleanup
                atexit.unregister(cleanup_chart)
        except Exception as e:
            print(f"   ❌ Error showing chart: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("\nOpening chart in browser...")
        try:
            chart.show(block=True)
        except Exception as e:
            print(f"❌ Error showing chart: {e}")
            import traceback
            traceback.print_exc()
    
    return chart


def find_csv_files(root_dir: Path) -> list:
    """Find all CSV files in the project directory."""
    csv_files = []
    
    # Directories to skip
    skip_dirs = {'.git', '__pycache__', 'node_modules', '.venv', 'venv', '.cursor'}
    
    for path in root_dir.rglob('*.csv'):
        # Skip files in excluded directories
        if any(skip_dir in path.parts for skip_dir in skip_dirs):
            continue
        csv_files.append(path)
    
    # Sort by modification time (most recent first)
    csv_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    
    return csv_files


def interactive_csv_selector(project_root: Path) -> Optional[Path]:
    """Display an interactive menu to select a CSV file."""
    print("\n" + "="*60)
    print("📁 SELECT A CSV FILE TO VISUALIZE")
    print("="*60)
    
    csv_files = find_csv_files(project_root)
    
    if not csv_files:
        print("\n❌ No CSV files found in the project directory.")
        return None
    
    print(f"\nFound {len(csv_files)} CSV files (sorted by most recent):\n")
    
    for i, csv_path in enumerate(csv_files, 1):
        # Show relative path from project root
        rel_path = csv_path.relative_to(project_root)
        # Get file size
        size_kb = csv_path.stat().st_size / 1024
        # Get modification time
        from datetime import datetime
        mtime = datetime.fromtimestamp(csv_path.stat().st_mtime)
        mtime_str = mtime.strftime("%Y-%m-%d %H:%M")
        
        print(f"  [{i:2d}] {rel_path}")
        print(f"       ({size_kb:.1f} KB, modified: {mtime_str})")
    
    print(f"\n  [0] Cancel")
    print()
    
    while True:
        try:
            choice = input("Enter number to select (or 0 to cancel): ").strip()
            
            if choice == '0' or choice.lower() == 'q':
                print("\n❌ Cancelled.")
                return None
            
            idx = int(choice) - 1
            if 0 <= idx < len(csv_files):
                selected = csv_files[idx]
                print(f"\n✅ Selected: {selected.relative_to(project_root)}")
                return selected
            else:
                print(f"❌ Invalid selection. Please enter 1-{len(csv_files)} or 0 to cancel.")
        except ValueError:
            print("❌ Please enter a valid number.")
        except KeyboardInterrupt:
            print("\n\n❌ Cancelled.")
            return None


def main():
    """Main function for command-line usage."""
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize backtest results')
    parser.add_argument(
        '--results',
        type=str,
        default=None,
        help='Path to backtest results CSV file (if not provided, shows interactive selector)'
    )
    parser.add_argument(
        '--select', '-s',
        action='store_true',
        help='Force interactive CSV file selection'
    )
    parser.add_argument(
        '--price-data',
        type=str,
        default='/Users/maxsimpson/Desktop/Coding/backtesting/btc_4h_binance_perps.parquet',
        help='Path to price data parquet file'
    ) 
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output HTML file path (optional)'
    )
    parser.add_argument(
        '--fast-period',
        type=int,
        default=29,
        help='Fast SMA period (default: 22)'
    )
    parser.add_argument(
        '--slow-period',
        type=int,
        default=32,
        help='Slow SMA period (default: 51)'
    )
    parser.add_argument(
        '--show-tp-sl',
        action='store_true',
        help='Show TP/SL lines (may impact performance with many trades)'
    )
    parser.add_argument(
        '--show-connections',
        action='store_true',
        help='Show connection lines between entry/exit (may impact performance)'
    )
    
    args = parser.parse_args()
    
    # Resolve paths relative to project root
    project_root = Path(__file__).parent.parent
    
    # Determine results path
    if args.select or args.results is None:
        # Interactive selection mode
        selected_path = interactive_csv_selector(project_root)
        if selected_path is None:
            sys.exit(0)
        results_path = selected_path
    else:
        results_path = project_root / args.results
    
    price_data_path = project_root / args.price_data
    
    output_path = None
    if args.output:
        output_path = project_root / args.output
    
    try:
        chart = visualize_backtest_results(
            results_csv_path=str(results_path),
            price_data_path=str(price_data_path),
            output_path=str(output_path) if output_path else None,
            fast_period=args.fast_period,
            slow_period=args.slow_period,
            show_tp_sl_lines=args.show_tp_sl,
            show_connection_lines=args.show_connections
        )
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
