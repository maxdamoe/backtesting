# Using the Long Exit Regression in the 4h Strategy

## Regression summary (at_exit_* vs long trade PnL)

- **Favorable at exit** (positive coef, significant): `at_exit_dist_from_fast_sma_4h_p`, `at_exit_crossover_strength_pct`, `at_exit_atr_ratio`  
  → Exiting when price is well above the fast SMA, or when crossover strength / ATR ratio is high, is associated with better PnL.

- **Unfavorable at exit** (negative coef, significant):  
  - `at_exit_dist_from_slow_sma_4h_` → Price far above slow SMA at exit → worse PnL (overextension).  
  - `at_exit_volatility_ratio` → High short/long vol ratio at exit → worse PnL.  
  - `at_exit_range_position_pct` → Price near top of 4h range at exit → worse PnL (exhaustion / reversal risk).

## Low-overfit ways to use this in exits

1. **Range-position-adjusted Chandelier for longs (implemented)**  
   When price is high in its recent range (`range_position_pct` high), the regression says exiting there is associated with worse PnL—we often exit after the best point. So we **tighten** the long Chandelier trail when range position is high, to lock profit earlier. Same idea as the existing range-position adjustment for shorts; we use the same squared-deviation formula and grid the multiplier (e.g. `[None, 0.2, 0.4, 0.6]`) instead of a single regression-derived number.

2. **Overextension vs slow SMA (future)**  
   When `(close - slow_sma) / slow_sma` exceeds a **grid-tested** threshold (e.g. 3%, 5%, 7%), either tighten the long Chandelier for that bar or add a simple “exit when overextended” rule. Keep thresholds in a small grid; avoid fitting a single coefficient from the regression.

3. **Volatility ratio (future, optional)**  
   High `at_exit_volatility_ratio` → worse PnL. Could add `volatility_ratio` to the backtest’s precomputed series and a grid param to tighten the long Chandelier when ratio is above a threshold. Lower priority; more moving parts and overfitting risk.

## Anti-overfitting principles

- **Grid, don’t fit:** Use multiplier ranges and threshold grids (e.g. range_pos mult in `[0.2, 0.4, 0.6]`), not a single number from the regression.  
- **Reuse existing structure:** Range-position for longs mirrors the already-tested shorts logic (same formula, different direction).  
- **Combine with other exits:** Let Chandelier (optionally ADX + range-position) work alongside breakeven, SL off fast SMA, and SL off entry; don’t rely on one signal alone.  
- **Validate out-of-sample:** Any new exit logic should be checked on data/windows not used for the regression.
