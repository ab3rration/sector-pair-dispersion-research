# Sector Pair & Industry Dispersion Research Knowledge Base

## Target Domain
Empirical falsification of **Cross-Sectional Pairs, Lead-Lag & Industry Dispersion** using `yfinance` daily OHLCV.

## Core Hypotheses to Test
1. **Sector Leader -> Laggard Catch-Up (`T+1`):** When a mega-cap bellwether (`NVDA`, `XOM`, `JPM`, `UNH`, `AAPL`, `MSFT`, `CAT`) makes an extreme non-earnings move (`|r| >= 3%`), test whether peer ETFs or #2/#3 competitors lag at `T_0` Close and catch up by `T+1` Close.
2. **Commodity Producer vs. Spot ETF Divergence:** Short-term rolling z-score mean reversion between commodity ETFs (`USO`, `GLD`, `UNG`, `COPX`) and underlying equity baskets (`XOP`, `GDX`, `FCX`, `SLV`).
3. **Intra-Industry ETF Pair Cointegration / Relative Dispersion (`SMH/IGV`, `XLF/KRE`, `XLY/XLP`, `XLE/OIH`):** Overnight and multi-day rolling z-score spread reversion with hard time stops (`<= 5` trading days), executed long-only on the lagging/oversold leg in a cash account.

## Explicit Exclusions
- Exclude single-stock earnings/filing events (Repos #1, #2, #5) and standalone calendar seasonality (Repo #4).

## Mandatory Guardrails
- **Rolling OOS Estimation:** Z-scores, betas, and cointegration stats MUST use strictly trailing rolling windows (`t-60` to `t-1`). ZERO full-sample look-ahead!
- **Real Data Only:** `yfinance` daily OHLCV. Zero synthetic/random data.
- **Slippage & Realism:** `10-15 bps` round-trip slippage per leg, `< $2,000` Fidelity cash account, long-only.
- **Kill Gates:** `OOS (2025-2026) Events >= 60`, `OOS Profit Factor >= 1.25`, `date-clustered t-stat >= 2.5`, `Control Diff >= +0.25%`, `top1_trade_profit_share <= 0.40`.
