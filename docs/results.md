# Walk-forward results

Run on 2026-12-15 with nextcandle 0.1.0. Data: Binance spot klines. 1m: 2026-11-14 to 2026-12-14 (43,199 candles); 5m: 2026-08-16 to 2026-12-14 (34,559); 15m: 2025-12-19 to 2026-12-14 (34,559). Train 4,000 candles, test 1,000, rolling by 1,000. Fees: 10 bps per side (Binance spot taker).

"Best single" is the one rule and parameter set that ranked first on each training window, scored on the next test window. "Top-3" is a vote of the three best different rules from each training window. Buy and hold is over the same test windows; these months were a falling market, so beating buy and hold here says little.

| Market | Folds | Best single: calls | hit | p | gross bps | net bps | Top-3: calls | hit | p | gross bps | net bps | Buy and hold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BTCUSDT 1m | 38 | 666 | 53.0% | 0.13 | +1.20 | -18.80 | 2550 | 51.2% | 0.21 | +0.74 | -19.26 | -26.4% |
| BTCUSDT 5m | 30 | 589 | 53.8% | 0.07 | +0.39 | -19.61 | 1927 | 51.7% | 0.13 | +0.07 | -19.93 | -38.7% |
| BTCUSDT 15m | 30 | 622 | 50.6% | 0.78 | +1.15 | -18.85 | 1976 | 50.8% | 0.49 | +0.51 | -19.49 | -40.0% |
| ETHUSDT 1m | 38 | 835 | 48.5% | 0.41 | -0.13 | -20.13 | 2383 | 51.1% | 0.31 | +0.48 | -19.52 | -18.2% |
| ETHUSDT 5m | 30 | 580 | 53.3% | 0.12 | +0.81 | -19.19 | 1923 | 51.4% | 0.24 | -0.22 | -20.22 | -39.8% |
| ETHUSDT 15m | 30 | 637 | 53.1% | 0.13 | +1.52 | -18.48 | 1812 | 48.8% | 0.34 | +0.34 | -19.66 | -37.6% |
| SOLUSDT 1m | 38 | 730 | 48.9% | 0.58 | +0.42 | -19.58 | 2354 | 50.3% | 0.76 | +0.21 | -19.79 | -21.5% |
| SOLUSDT 5m | 30 | 503 | 50.7% | 0.79 | +0.10 | -19.90 | 1893 | 49.2% | 0.49 | -0.41 | -20.41 | -44.0% |
| SOLUSDT 15m | 30 | 581 | 50.6% | 0.80 | -1.01 | -21.01 | 1998 | 50.8% | 0.46 | +0.50 | -19.50 | -43.9% |

With lower fees (2 bps per side, roughly a maker or high-tier futures rate) the net numbers rise by 16 bps per trade and are still negative in every market. Even at zero fees the edge is between -1 and +1.5 bps per call, which is inside what slippage alone would eat.

