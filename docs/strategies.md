# Strategy library

Every rule in nextcandle comes from a public trading-education video. I pulled the auto-generated English subtitles of 119 videos from nine channels with yt-dlp (no video download), read the parts that describe concrete setups, and turned each setup into a short, testable rule. The summaries below are my own wording; no transcript text is copied. The full list of videos is in [videos.md](videos.md).

Channels: Adam Khoo, Brooks Trading Course, Humbled Trader, No Nonsense Forex, Rayner Teo, SMB Capital, TRADING RUSH, The Trading Channel, UKspreadbetting.

## How a rule becomes code

- A rule votes on every closed candle: up (+1), down (-1) or no view (0). The vote is a bet on the **next** candle only, entered at its open and closed at its close.
- A vote may only use candles up to and including the one it is made on. A test (`tests/test_strategies.py`) re-runs every rule on a truncated history and fails if any vote changes, so no rule can peek ahead.
- Each rule has a small parameter grid. `nextcandle optimize` picks parameters on a training window and scores them on the next, unseen window.
- Video setups usually come with stops, targets and discretion ("wait for a clean trend"). Those parts can't be reduced to a one-candle bet, so read each rule as the core trigger of the setup, not the whole method.

## Out-of-sample result per rule

Pooled over 9 walk-forward runs (BTC, ETH and SOL against USDT on 1m, 5m and 15m candles from Binance, 38 or 30 folds each, train 4,000 / test 1,000 candles). Parameters were picked on each training window; only test-window calls are counted. Gross is before fees; Binance spot charges about 10 bps per side, so a trade needs about **20 bps gross** just to break even.

| Rule | Family | OOS calls | Hit rate | p vs 50% | Avg gross per call | Runs with gross > 0 |
|---|---|---:|---:|---:|---:|---:|
| `stoch_trend` | momentum | 17,556 | 51.2% | 0.002 | +0.59 bps | 8/9 |
| `rsi_reversion` | mean reversion | 10,493 | 52.3% | 0.000 | +0.47 bps | 9/9 |
| `engulfing_level` | price action | 15,214 | 50.6% | 0.134 | +0.35 bps | 8/9 |
| `rsi_divergence` | mean reversion | 9,343 | 53.8% | 0.000 | +0.26 bps | 6/9 |
| `false_break` | price action | 6,377 | 51.8% | 0.005 | +0.25 bps | 6/9 |
| `ema_pullback` | trend following | 67,971 | 48.2% | 0.000 | +0.21 bps | 6/9 |
| `reversal_last` | baseline | 285,510 | 51.6% | 0.000 | +0.09 bps | 6/9 |
| `inside_bar` | price action | 15,553 | 48.2% | 0.000 | +0.08 bps | 6/9 |
| `pin_bar` | price action | 10,066 | 52.1% | 0.000 | +0.06 bps | 5/9 |
| `momentum_last` | baseline | 284,475 | 49.0% | 0.000 | +0.06 bps | 4/9 |
| `ma200_side` | trend following | 262,070 | 48.8% | 0.000 | +0.04 bps | 6/9 |
| `vwap_dip` | mean reversion | 16,598 | 48.8% | 0.001 | +0.03 bps | 3/9 |
| `brooks_two_bars` | price action | 15,061 | 49.2% | 0.061 | -0.01 bps | 4/9 |
| `supertrend` | trend following | 79,757 | 48.3% | 0.000 | -0.03 bps | 4/9 |
| `adx_di` | trend following | 135,409 | 47.8% | 0.000 | -0.03 bps | 3/9 |
| `bb_fade` | mean reversion | 9,524 | 55.4% | 0.000 | -0.05 bps | 4/9 |
| `macd_trend` | trend following | 4,766 | 50.1% | 0.851 | -0.06 bps | 5/9 |
| `bb_momentum` | momentum | 19,784 | 44.5% | 0.000 | -0.07 bps | 2/9 |
| `bb_squeeze` | volatility | 13,280 | 45.6% | 0.000 | -0.11 bps | 4/9 |
| `ssl_channel` | trend following | 118,675 | 47.9% | 0.000 | -0.11 bps | 1/9 |
| `aroon_trend` | trend following | 19,104 | 45.7% | 0.000 | -0.22 bps | 3/9 |
| `donchian_breakout` | trend following | 28,958 | 44.9% | 0.000 | -0.24 bps | 2/9 |
| `three_soldiers` | momentum | 5,511 | 45.3% | 0.000 | -0.71 bps | 2/9 |

What this says, plainly:

- **No rule makes money after fees.** The best average gross edge is well under 1 bp per call, against roughly 20 bps of round-trip fees.
- Some hit rates are reliably different from 50%. Short-term mean-reversion rules (`bb_fade`, `rsi_divergence`, `rsi_reversion`, `reversal_last`) are right more often than not, while breakout and momentum rules (`donchian_breakout`, `three_soldiers`, `aroon_trend`, `bb_momentum`) are right *less* than half the time on these timeframes. That's a real pattern, but it's too small to pay the fees.
- A higher hit rate doesn't mean profit. `bb_fade` wins 55% of its calls and still loses money gross, because its losing candles are bigger than its winning ones.
- The baselines (`momentum_last`, `reversal_last`) are there on purpose. A named strategy that can't beat "fade the last candle" isn't adding anything.

Reproduce with `nextcandle optimize --symbol BTCUSDT --interval 5m --days 120 --train 4000 --test 1000` (and the other pairs). Raw numbers: [results.md](results.md).

## The rules

### `adx_di`: ADX trend strength with DI direction

*trend following*. Only when ADX shows a strong trend (over the threshold), vote with the stronger of +DI and -DI; stay out of weak, choppy markets.

Parameter grid: `n` in [14], `thr` in [20, 30] (default {'n': 14, 'thr': 25}).

Sources:

- UKspreadbetting: [Trend Strength and Trend Following](https://www.youtube.com/watch?v=CyLnE7F2QaY)
- No Nonsense Forex: [Forex Trend Indicators for the No Nonsense Forex Algorithm](https://www.youtube.com/watch?v=YWNloLjXqeI)

### `aroon_trend`: Aroon fully stretched, with a 200 EMA filter

*trend following*. Aroon Up at 100 with Aroon Down at 0 (a brand-new high and no recent low) above the 200 EMA votes up; the mirror below the EMA votes down.

Parameter grid: `n` in [14, 25], `trend` in [0, 200], `edge` in [100, 90] (default {'n': 14, 'trend': 200, 'edge': 100}).

Sources:

- TRADING RUSH: [I TESTED High Win Rate Strategy 200 TIMES (Broke Win Rate Record)](https://www.youtube.com/watch?v=dJWMTrg9Vok)

### `bb_fade`: Range fade at the Bollinger bands

*mean reversion*. In a quiet market (ADX under adx_max), a close below the lower band votes up and a close above the upper band votes down: buy support, sell resistance inside a range.

Parameter grid: `k` in [2.0, 2.5], `adx_max` in [20, 25] (default {'n': 20, 'k': 2.0, 'adx_max': 20}).

Sources:

- UKspreadbetting: [MEAN REVERSION VS TREND FOLLOWING 💡](https://www.youtube.com/watch?v=oG0KaQ2rVok)
- UKspreadbetting: [Trend Trading vs Mean Reversion Strategies - Which is Better? 📈](https://www.youtube.com/watch?v=fW3JdHrLzVI)
- TRADING RUSH: [I TESTED Highest Win Rate Strategy 200 TIMES (Unbelievable) | Beats All Strategies](https://www.youtube.com/watch?v=8_QWC2KzRUA)

### `bb_momentum`: Close outside the Bollinger band, with the trend

*momentum*. A close above the upper band (default 20, 2) is fresh upward pressure: vote up if price is also above the trend average. A close under the lower band below the average votes down.

Parameter grid: `k` in [2.0, 2.5], `trend` in [0, 200] (default {'n': 20, 'k': 2.0, 'trend': 200}).

Sources:

- TRADING RUSH: [I TESTED Highest Win Rate Strategy 200 TIMES (Unbelievable) | Beats All Strategies](https://www.youtube.com/watch?v=8_QWC2KzRUA)

### `bb_squeeze`: Bollinger squeeze breakout

*volatility*. When band width is in its lowest slice of the last 100 candles, the market is coiling; a close outside the bands votes in the breakout direction.

Parameter grid: `n` in [20], `k` in [1.5, 2.0], `pct` in [0.1, 0.25] (default {'n': 20, 'k': 2.0, 'pct': 0.2, 'window': 100}).

Sources:

- TRADING RUSH: [I TESTED Highest Win Rate Strategy 200 TIMES (Unbelievable) | Beats All Strategies](https://www.youtube.com/watch?v=8_QWC2KzRUA)
- UKspreadbetting: [Trend Trading vs Mean Reversion Strategies - Which is Better? 📈](https://www.youtube.com/watch?v=fW3JdHrLzVI)

### `brooks_two_bars`: Two strong trend bars after a pullback

*price action*. After a pullback, a second consecutive bull bar closing near its high says the odds favour going higher; vote up. Two bear bars closing near their lows after a bounce vote down.

Parameter grid: `close_pct` in [0.2, 0.33], `pullback` in [3, 5] (default {'close_pct': 0.25, 'pullback': 5}).

Sources:

- Brooks Trading Course: [Al Brooks - Trading Room Sample - Thursday 0930 1200 ET](https://www.youtube.com/watch?v=cFKK2w40Yfw)
- Brooks Trading Course: [Price Action Rose Trading the 2 minute Chart](https://www.youtube.com/watch?v=_lXBNYS-5S8)
- Brooks Trading Course: [Tim Fairweather - Trading Room Sample - Friday 0900-1200 ET](https://www.youtube.com/watch?v=LOQ8Zlnb9kU)
- Brooks Trading Course: [Brooks Price Action: Trading Opening Breakouts & Reversals](https://www.youtube.com/watch?v=yGDYNoY3b68)

### `donchian_breakout`: Channel breakout (turtle-style)

*trend following*. A close above the highest high of the last n candles votes up, a close below the lowest low votes down. Classic trend following: buy strength, sell weakness.

Parameter grid: `n` in [10, 20, 55] (default {'n': 20}).

Sources:

- UKspreadbetting: [Why does Trend Following Trading Work?](https://www.youtube.com/watch?v=jaUNBs__ggE)
- UKspreadbetting: [Trend Strength and Trend Following](https://www.youtube.com/watch?v=CyLnE7F2QaY)
- Brooks Trading Course: [Brooks Price Action: Trading Opening Breakouts & Reversals](https://www.youtube.com/watch?v=yGDYNoY3b68)
- Adam Khoo: [Gold Breakout to a High. Is it a Buy?](https://www.youtube.com/watch?v=56S3Um0aF4M)

### `ema_pullback`: Trend pullback to the moving average

*trend following*. In an uptrend (fast EMA over slow EMA, price over slow EMA), wait for price to dip into the fast EMA and close back up. Mirror for downtrends.

Parameter grid: `fast` in [10, 20], `slow` in [50, 100], `tol` in [0.0005, 0.002] (default {'fast': 20, 'slow': 50, 'tol': 0.001}).

Sources:

- Rayner Teo: [Price Action Trading: How to Identify and Follow the Trend (My Secret Technique)](https://www.youtube.com/watch?v=XxHEnliAdzQ)
- Adam Khoo: [Swing Trading the Stock Market Pullback Part 1 of 2](https://www.youtube.com/watch?v=JpeRll7tu48)
- The Trading Channel: [Top 3 Price Action Trading Strategies For Beginners To Become Profitable... (In 3-6 Months)](https://www.youtube.com/watch?v=w3nwil4KV-8)
- The Trading Channel: [Ultimate Beginners Guide To Price Action Trading (Full Course: Beginner To Advanced)](https://www.youtube.com/watch?v=vbM2R2CM96Q)

### `engulfing_level`: Engulfing candle at support or resistance

*price action*. A bullish engulfing candle whose low tags the recent swing low (support) votes up; a bearish engulfing at the recent swing high votes down.

Parameter grid: `lookback` in [20, 50], `tol_atr` in [0.3, 1.0], `need_level` in [True, False] (default {'lookback': 20, 'tol_atr': 0.5, 'need_level': True}).

Sources:

- UKspreadbetting: [Bearish Engulfing Candlestick Chart Pattern Interpretation 🏯](https://www.youtube.com/watch?v=7LqdrKcfsZo)
- Rayner Teo: [Candlestick Patterns For Beginners (The Ultimate Guide)](https://www.youtube.com/watch?v=_McKwJrKtHM)
- Rayner Teo: [The Ultimate Candlestick Patterns Trading Course (For Beginners)](https://www.youtube.com/watch?v=_I1omSmy44Q)
- The Trading Channel: [Beginners Guide To SUPPORT & RESISTANCE (A Simple Strategy That Actually Works)](https://www.youtube.com/watch?v=C2qRW9_via4)

### `false_break`: False break of support or resistance

*price action*. In an uptrend, price pokes under the recent support and then closes back above it: the breakdown failed and trapped sellers, vote up. Mirror at resistance in a downtrend.

Parameter grid: `lookback` in [10, 20, 50], `trend` in [0, 50] (default {'lookback': 20, 'trend': 50}).

Sources:

- Rayner Teo: [Professional Price Action Trading Strategies To Profit In Bull & Bear Markets](https://www.youtube.com/watch?v=gBoq7jLd6ec)
- Rayner Teo: [3 Best Price Action Strategies I've Learned Over 10 Years Of Trading](https://www.youtube.com/watch?v=FRHE-ft4dVo)
- Rayner Teo: [11 Price Action Trading Strategies & Techniques That Work](https://www.youtube.com/watch?v=GS3-fE94jvk)
- Rayner Teo: [The Ultimate Chart Patterns Trading Course (Expert In 1 Hour)](https://www.youtube.com/watch?v=sWTnFS10tdQ)

### `inside_bar`: Inside bar breakout

*price action*. A candle that sits inside the previous one (the mother bar) is a pause; the first close beyond the mother bar's high or low votes that way.

Parameter grid: `trend` in [0, 50] (default {'trend': 0}).

Sources:

- Brooks Trading Course: [5 Steps to Finding Today's Trades](https://www.youtube.com/watch?v=AGyOld9iY8U)
- Brooks Trading Course: [Tim Fairweather - Trading Room Sample - Friday 0900-1200 ET](https://www.youtube.com/watch?v=LOQ8Zlnb9kU)
- Rayner Teo: [11 Price Action Trading Strategies & Techniques That Work](https://www.youtube.com/watch?v=GS3-fE94jvk)

### `ma200_side`: Which side of the long moving average

*trend following*. The oldest trend filter there is: above the long average the trend is up, below it is down. Votes every candle, so it mainly serves as context for the other rules.

Parameter grid: `n` in [100, 200], `band` in [0.0, 0.002] (default {'n': 200, 'band': 0.0}).

Sources:

- TRADING RUSH: [Moving Average That Saved Millions Of Dollars](https://www.youtube.com/watch?v=1Dt-5dEO7qA)
- TRADING RUSH: [Testing 87% Win Rate Strategy 100 TIMES (Actually Worked)](https://www.youtube.com/watch?v=HWhTbBFUO3Y)
- TRADING RUSH: [I TESTED High Win Rate Strategy 200 TIMES (Broke Win Rate Record)](https://www.youtube.com/watch?v=dJWMTrg9Vok)

### `macd_trend`: MACD cross with a 200 EMA trend filter

*trend following*. Above the long EMA, a MACD line crossing up through its signal line below zero votes up; below the EMA, a cross down above zero votes down.

Parameter grid: `trend` in [100, 200], `fast` in [8, 12], `slow` in [21, 26] (default {'trend': 200, 'fast': 12, 'slow': 26, 'signal': 9}).

Sources:

- TRADING RUSH: [I analyzed 300 TRADES and found this !?](https://www.youtube.com/watch?v=Wb96Gv2Epko)
- Adam Khoo: [How Traders Anticipate Price Reversals with Divergence Part 1 of 2](https://www.youtube.com/watch?v=totih-TzLf4)
- TRADING RUSH: [Moving Average That Saved Millions Of Dollars](https://www.youtube.com/watch?v=1Dt-5dEO7qA)

### `pin_bar`: Pin bar rejection (hammer / shooting star)

*price action*. A long lower wick (at least wick_ratio times the body) near the recent low shows buyers rejecting lower prices; a long upper wick near the recent high shows sellers.

Parameter grid: `wick_ratio` in [2.0, 3.0], `lookback` in [20, 50], `tol_atr` in [0.5, 1.0] (default {'wick_ratio': 2.0, 'lookback': 20, 'tol_atr': 0.5}).

Sources:

- Rayner Teo: [Candlestick Patterns For Beginners (The Ultimate Guide)](https://www.youtube.com/watch?v=_McKwJrKtHM)
- Rayner Teo: [Beginners Guide To Candlestick Patterns (Easy Explanation)](https://www.youtube.com/watch?v=dxthVCHNEc8)
- The Trading Channel: [Price Action Entries For Beginner and Struggling Traders (That Actually Work)](https://www.youtube.com/watch?v=TpIgB1sYlhE)
- Adam Khoo: [How Traders Anticipate Price Reversals with Divergence Part 1 of 2](https://www.youtube.com/watch?v=totih-TzLf4)

### `rsi_divergence`: RSI divergence at a fresh swing

*mean reversion*. Price makes a lower low than its previous swing low while RSI makes a higher low: selling is fading, vote up. A higher high in price with a lower RSI high votes down.

Parameter grid: `n` in [9, 14], `swing` in [3, 5], `span` in [20, 40] (default {'n': 14, 'swing': 5, 'span': 30}).

Sources:

- Adam Khoo: [How Traders Anticipate Price Reversals with Divergence Part 1 of 2](https://www.youtube.com/watch?v=totih-TzLf4)
- UKspreadbetting: [What is Trend Following?  How do you spot Trends in the Forex Markets?](https://www.youtube.com/watch?v=WP_5m_qc-1s)
- Rayner Teo: [3 Best Price Action Strategies I've Learned Over 10 Years Of Trading](https://www.youtube.com/watch?v=FRHE-ft4dVo)
- The Trading Channel: [The Only Technical Analysis Video You Will Ever Need... (Full Course: Beginner To Advanced)](https://www.youtube.com/watch?v=eynxyoKgpng)

### `rsi_reversion`: Short RSI pullback in the direction of the trend

*mean reversion*. Price above its long average with a deeply oversold short RSI votes up (buy the dip in an uptrend); price below the average with overbought RSI votes down.

Parameter grid: `n` in [2, 5], `lo` in [5, 15], `trend` in [50, 200] (default {'n': 2, 'lo': 10, 'hi': 90, 'trend': 200}).

Sources:

- No Nonsense Forex: [The RSI Indicator is one of the WORST Forex Indicators You Could Possibly Use.](https://www.youtube.com/watch?v=xIxRXH_yYG0)
- UKspreadbetting: [MEAN REVERSION VS TREND FOLLOWING 💡](https://www.youtube.com/watch?v=oG0KaQ2rVok)
- The Trading Channel: [The Only Technical Analysis Video You Will Ever Need... (Full Course: Beginner To Advanced)](https://www.youtube.com/watch?v=eynxyoKgpng)

### `ssl_channel`: SSL channel direction

*trend following*. Two averages, one of highs and one of lows. Close above the high average flips the channel bullish, close below the low average flips it bearish; vote the current side (or only the flip).

Parameter grid: `n` in [10, 20], `flip_only` in [False, True] (default {'n': 10, 'flip_only': False}).

Sources:

- No Nonsense Forex: [Top 100 Forex Indicator - The SSL](https://www.youtube.com/watch?v=Jv6KVnxdCjQ)

### `stoch_trend`: Stochastic cross in the trend direction

*momentum*. With price above the trend EMA, %K crossing up through %D from oversold votes up; below the EMA, a cross down from overbought votes down.

Parameter grid: `k` in [5, 14], `trend` in [50, 200], `lo` in [20, 30] (default {'k': 14, 'trend': 50, 'lo': 20, 'hi': 80}).

Sources:

- Adam Khoo: [Swing Trading the Stock Market Pullback Part 1 of 2](https://www.youtube.com/watch?v=JpeRll7tu48)
- Adam Khoo: [Stock Market too High? Profit from the Correction!](https://www.youtube.com/watch?v=rgxHXOk7oeo)

### `supertrend`: Supertrend (ATR trailing stop) direction

*trend following*. An ATR-based trailing line flips when price closes through it; the vote is the current side of the line. Only votes on the flip when mode is 'flip'.

Parameter grid: `n` in [10, 14], `mult` in [2.0, 3.0], `flip_only` in [False, True] (default {'n': 10, 'mult': 3.0, 'flip_only': False}).

Sources:

- No Nonsense Forex: [The ATR Indicator Is The Single Best Indicator Forex Traders Can Have (Use It or Lose It)](https://www.youtube.com/watch?v=086ozcHDZPw)
- No Nonsense Forex: [Forex Trend Indicators for the No Nonsense Forex Algorithm](https://www.youtube.com/watch?v=YWNloLjXqeI)

### `three_soldiers`: Three soldiers / three crows

*momentum*. n strong candles in a row in one direction (each closing higher, body over half its range) show momentum; vote for one more.

Parameter grid: `n` in [3, 4], `min_body` in [0.5, 0.65] (default {'n': 3, 'min_body': 0.5}).

Sources:

- UKspreadbetting: [What is a CandleStick Pattern? How to Use It? 👍](https://www.youtube.com/watch?v=WBrlUGFOsAY)
- Rayner Teo: [The Ultimate Candlestick Patterns Trading Course (For Beginners)](https://www.youtube.com/watch?v=_I1omSmy44Q)

### `vwap_dip`: Buy the dip to a rolling VWAP in an uptrend

*mean reversion*. When price trades above its volume-weighted average and the trend is up, a dip that tags the VWAP and closes back above it votes up; the mirror in a downtrend votes down.

Parameter grid: `n` in [24, 48, 96], `trend` in [50, 100] (default {'n': 48, 'trend': 100}).

Sources:

- Humbled Trader: [BUY THE DIP - Learn This Profitable Trading Strategy in 20Mins](https://www.youtube.com/watch?v=VfJnF7c4yIk)
- Humbled Trader: [Live Trading on the 5-Minute Time Frame (how I keep it simple)](https://www.youtube.com/watch?v=gn02_Ic9i5U)
- Humbled Trader: [The Most Consistently Profitable Trading Strategy (Step-by-step guide)](https://www.youtube.com/watch?v=0e6Oml0L5UM)
- SMB Capital: [Scalping: An effective and highly profitable trading strategy](https://www.youtube.com/watch?v=8F3mdBtygzQ)

### `momentum_last`: Baseline: follow the last n candles

*baseline*. Not from any educator. Votes the direction of the last n-candle move. Kept to check whether the named strategies beat something this simple.

Parameter grid: `n` in [1, 3] (default {'n': 1}).

Sources: none. This is a control, not an educator's strategy.

### `reversal_last`: Baseline: fade the last n candles

*baseline*. Not from any educator. Votes against the last n-candle move (short-term mean reversion).

Parameter grid: `n` in [1, 3] (default {'n': 1}).

Sources: none. This is a control, not an educator's strategy.

