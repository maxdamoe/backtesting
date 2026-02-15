"""
Download all historical ETH-USDT kline data from Binance USDT-margined
perpetual futures (perps) and save as Parquet.
Downloads both 4-hour and 1-minute data. Uses Binance Futures public API (no API key required).

Note: Binance returns HTTP 451 from some regions (e.g. US). Use a VPN or run from
a non-restricted region if you see that error. Optional: set HTTPS_PROXY env var.
"""

import requests
import pandas as pd
import time
import os
from datetime import datetime

# Binance USDT-M Futures (perps) klines endpoint
BINANCE_FUTURES_KLINES_URL = "https://fapi.binance.com/fapi/v1/klines"
SYMBOL = " BTCUSDT"
LIMIT = 1500  # Futures API allows up to 1500 per request
INTERVALS = ["4h", "1m"]  # Download both 4h and 1m (1m will take longer)

# Optional proxy (e.g. HTTPS_PROXY or HTTP_PROXY) for restricted regions
SESSION = requests.Session()
if os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY"):
    SESSION.proxies = {
        "http": os.environ.get("HTTP_PROXY", ""),
        "https": os.environ.get("HTTPS_PROXY", os.environ.get("HTTP_PROXY", "")),
    }
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (compatible; BinanceData/1.0)"})


def fetch_klines(symbol: str, interval: str) -> pd.DataFrame | None:
    """
    Fetch all historical klines from Binance USDT-margined perps by paginating
    backward from now. Binance returns candles with openTime >= startTime;
    we use endTime to go backward.
    """
    all_klines = []
    end_time = None  # None = up to latest

    print(f"Fetching {symbol} {interval} perps data from Binance (oldest first)...")

    while True:
        params = {
            "symbol": symbol,
            "interval": interval,
            "limit": LIMIT,
        }
        if end_time is not None:
            params["endTime"] = end_time

        try:
            resp = SESSION.get(BINANCE_FUTURES_KLINES_URL, params=params, timeout=30)
            if resp.status_code == 451:
                raise RuntimeError(
                    "Binance returned 451 (access restricted in your region). "
                    "Use a VPN or set HTTPS_PROXY to fetch from Binance."
                )
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as e:
            print(f"Request error: {e}")
            raise
        except ValueError as e:
            print(f"Response error: {e}")
            raise

        if not data:
            break

        # Binance returns ascending by open time; prepend so we build oldest-first
        all_klines = data + all_klines

        # Next batch: end before the oldest candle we just got
        oldest_open = data[0][0]
        end_time = oldest_open - 1

        if len(data) < LIMIT:
            break

        print(f"  Fetched {len(all_klines)} candles so far (oldest: {pd.Timestamp(oldest_open, unit='ms')})...")
        time.sleep(0.2)  # Be nice to the API

    if not all_klines:
        print("No data returned.")
        return None

    # Binance kline: [open time, open, high, low, close, volume, close time, ...]
    df = pd.DataFrame(
        all_klines,
        columns=[
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
            "ignore",
        ],
    )

    # Keep OHLCV + times
    df = df[["open_time", "close_time", "open", "high", "low", "close", "volume"]].copy()

    # Types
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)

    # Rename for consistency with your other data
    df = df.rename(columns={"open_time": "date"})
    df = df.drop(columns=["close_time"])

    # Drop duplicates (same open_time)
    df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)

    return df


def main():
    for interval in INTERVALS:
        df = fetch_klines(SYMBOL, interval)
        if df is None:
            print(f"Skipping {interval} (no data).")
            continue

        print(f"\nDownloaded {len(df)} {interval} candles (Binance ETH perps)")
        print(f"Date range: {df['date'].min()} to {df['date'].max()}")
        print(f"Columns: {list(df.columns)}")
        print(df.head())

        # e.g. eth_4h_binance_perps.parquet, eth_1m_binance_perps.parquet
        out_file = f"btc_{interval}_binance_perps.parquet"
        df.to_parquet(out_file, index=False, engine="pyarrow")
        size_mb = os.path.getsize(out_file) / (1024 * 1024)
        print(f"\nSaved to {out_file} ({size_mb:.2f} MB)")
        print("-" * 60)


if __name__ == "__main__":
    main()
