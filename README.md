# nextcandle

Calls the direction of the next candle (BUY, SELL or NO TRADE) about 10 seconds before the current one closes, and can trade that call at the next open. The call comes from an AI vision model that looks at a chart screenshot plus live indicators, backed by 21 rules taken from well-known trading educators. Paper trading is the default.

![Dashboard during a live paper run on Binance BTCUSDT 1m, rules only](docs/img/dashboard-live.png)

*Live paper run on real Binance BTCUSDT data, rule ensemble only (no AI key), 15 Dec 2026. No real money.*

> **Read this first.** Calling the next candle is close to a coin flip. I tested all 21 rules walk-forward on BTC, ETH and SOL (1m, 5m, 15m): some are right a bit more than half the time, but **none of them beats the trading fees** ([results](docs/results.md)). The AI layer is wired in but hasn't been tested with a real key yet. This is a tool for testing ideas honestly, not a money machine. Not financial advice. Don't trade money you can't lose.

## What it does

Every candle, on a clock synced to the exchange:

1. **T-10 s**: takes the last 120 candles, draws a chart PNG (or screenshots a real chart page with Playwright), and computes RSI, EMA 9/21/50, MACD, Bollinger, ATR, ADX and volume.
2. Runs the 21 rules. Their votes go to the AI as extra context, or decide on their own when there is no AI key.
3. Sends the chart and the numbers to the AI and asks for strict JSON: `{signal, confidence, reason}`. There's a hard timeout (8 s by default, and never past the candle close). A late or unreadable answer becomes NO TRADE.
4. **Next open**: if the call clears your confidence line and the risk checks, it places the trade, holds it for one candle and closes it.
5. Logs every call and trade to a JSONL ledger, and scores each call when its candle closes.

Risk controls: trade amount, max trades per session, confidence threshold, daily loss cap, cooldown after a loss, and a kill switch (create a file named `STOP` or press the button on the dashboard).

## Install

Python 3.12 or newer.

```bash
git clone https://github.com/iliyaghobady403-ops/nextcandle
cd nextcandle
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
nextcandle check          # config, Binance data, clock offset, which keys are set
```

## Try it in 30 seconds (no keys)

```bash
nextcandle demo           # replays 700 recorded BTCUSDT 5m candles through the whole loop
# open http://127.0.0.1:8710
```

The demo uses sample data shipped with the package and says so in the terminal. Add `--mock-ai` to see the AI path with fake answers.

## Run it on live data

```bash
nextcandle paper --symbol BTCUSDT --interval 5m
```

This trades on paper against live Binance prices (public data, no account needed) and serves the dashboard on http://127.0.0.1:8710. For settings, copy `nextcandle.example.toml` to `nextcandle.toml` and edit it.

## AI: works with no key, better with one

Out of the box `ai.provider = "auto"` picks Gemini if `GEMINI_API_KEY` is set, then Groq if `GROQ_API_KEY` is set, then Z.ai if `ZAI_API_KEY` is set, and otherwise a chain of free keyless vision gateways: [Kilo Gateway](https://kilo.ai) with `nvidia/nemotron-3.5-super-vl:free` (120B vision model, about 2-3 s), then Kilo's `nemotron-3-nano-omni`, then [BlockRun](https://blockrun.ai), then OVHcloud AI Endpoints (`qwen3-vl-30b-a3b`). No signup, no Authorization header. If one gateway is busy (HTTP 429) the next one is tried, as long as there's time left before the deadline; when none answers in time the candle is skipped.

The keyless gateways are shared and rate-limited per IP (Kilo allows about 200 requests an hour, BlockRun 100), so a 1m chart (60 calls an hour) fits, but don't run several bots from one IP. If you have HTTP proxies, `NEXTCANDLE_KEYLESS_PROXIES="http://host:port,http://host2:port"` makes the bot retry a 429 through the next one. Your chart image and indicator numbers go to whichever gateway answers, so use a key of your own if that bothers you. To turn it off: `ai.allow_keyless = false` (then the rules decide alone and the dashboard says "rules only (AI off)"), or `--no-ai`. Details and measured latency: [docs/free-keyless-ai.md](docs/free-keyless-ai.md).

**Gemini.** Create a free key in [Google AI Studio](https://aistudio.google.com/apikey), then:

```bash
export GEMINI_API_KEY=your-key      # Windows PowerShell: $env:GEMINI_API_KEY="your-key"
nextcandle paper
```

The default model is `gemini-3.5-flash-lite`: it's on the free tier, handles images, and answers fast. Google no longer publishes free-tier quotas (they show per project in AI Studio). Independent measurements put the Flash-Lite models at about 15 requests a minute and 500 a day, and the bigger Flash models at about 20 a day, so the bot keeps its own daily budget (`ai.daily_request_budget`, 450 by default). A 5m chart uses 288 calls a day. On 1m, set `ai.call_when = "rules_fire"` so the AI is only asked when the rules already have a candidate.

**Groq.** Set `GROQ_API_KEY` and run with `--ai-provider groq` (or `ai.provider = "groq"` in the config). It uses `qwen/qwen3.8-27b`, Groq's vision model. The free tier is 10 requests a minute and 100 a day, so use `call_when = "rules_fire"` or a 15m chart.

**Z.ai.** A free key from [z.ai](https://z.ai) in `ZAI_API_KEY` (or `--ai-provider zai`) gives `glm-4.6v-flash`, a free vision model, asked with thinking off (about 3.5 s). It's often busy (HTTP 429, code 1305 "overloaded"): the bot retries once if there's time, Because it's slow and busy, Z.ai sits after the keyless gateways in the chain (kilo > blockrun > ovh > glm-4.6v-flash > `glm-4.5-flash`, text only). With `allow_keyless = false` the chain is just the two Z.ai models.

Any other OpenAI-compatible endpoint with vision works through `provider = "openai-compatible"`, `base_url` and `api_key_env`.

Keys are read from environment variables only. They never go in the config file, the logs or the ledger.

## Check if the AI is any good

```bash
nextcandle evaluate --symbol BTCUSDT --interval 5m --days 14 --samples 40 --rpm 4
```

This asks the AI about 40 random past candles and scores it against the rules and a coin flip on the same candles. The prompt carries no dates, so the model can't recall the answer from what it knows about price history. 40 calls is too few to prove much; run it a few days in a row.

## Backtest and walk-forward

```bash
nextcandle backtest --symbol ETHUSDT --interval 15m --days 60
nextcandle optimize --symbol BTCUSDT --interval 5m --days 120 --train 4000 --test 1000 --save runs/best.json
```

`optimize` picks each rule's parameters on a training window and then scores them on the next window they never saw, rolling forward through the history. It only reports those unseen-window numbers: hit rate with a 95% interval, a binomial p-value against 50%, average gross and net return per trade, and buy and hold over the same windows.

To keep improving while the bot runs, let the optimiser re-run on fresh candles and point the bot at its output. The bot reloads the file when it changes:

```bash
nextcandle optimize --interval 1m --days 21 --train 6000 --test 1500 --save runs/best.json --every 3600 &
nextcandle paper --interval 1m     # with strategy.params_file = "runs/best.json"
```

## The rules

21 rules plus 2 baselines, each a small module in `nextcandle/strategies/`. They came from reading the subtitles of 119 videos by Rayner Teo, The Trading Channel, Adam Khoo, Brooks Trading Course (Al Brooks), SMB Capital, TRADING RUSH, Humbled Trader, UKspreadbetting and No Nonsense Forex. [docs/strategies.md](docs/strategies.md) has each rule in plain words, its source videos and its out-of-sample record. [docs/videos.md](docs/videos.md) lists every video.

`nextcandle strategies -v` prints them too.

## Real exchanges

| broker | what it does | keys |
|---|---|---|
| `paper` (default) | simulated fills with fees and slippage | none |
| `binance-spot-testnet` | real orders on [testnet.binance.vision](https://testnet.binance.vision), fake money | `BINANCE_TESTNET_API_KEY`, `BINANCE_TESTNET_API_SECRET` |
| `binance-futures-testnet` | USD-M futures demo, can short | `BINANCE_FUTURES_TESTNET_API_KEY`, `BINANCE_FUTURES_TESTNET_API_SECRET` |
| `binance-spot-live`, `binance-futures-live` | real money | `BINANCE_API_KEY`, `BINANCE_API_SECRET`, plus `i_understand_live_risk = true` |

Spot can't go short, so SELL calls are skipped there. To add another venue (MT5, another exchange), implement the four methods of `Broker` in `nextcandle/execution/base.py`. New markets plug in the same way through `DataSource` in `nextcandle/data/base.py`.

## Chart screenshot modes

`capture.mode = "render"` (default) draws the chart from the candles in about 100 ms. This is the picture the AI sees:

![Chart image sent to the AI](docs/img/chart-capture.png)

`capture.mode = "browser"` screenshots any chart page instead (`capture.url`, for example your TradingView layout). It keeps one headless Chromium open so each shot takes a fraction of a second. Needs `pip install -e ".[browser]"` and `playwright install chromium`.

## Docker

```bash
docker build -t nextcandle .
docker run --rm -p 127.0.0.1:8710:8710 -e GEMINI_API_KEY nextcandle
```

## Commands

| command | |
|---|---|
| `nextcandle paper` | live loop, always paper |
| `nextcandle run` | live loop with the broker from the config |
| `nextcandle demo` | replay recorded candles with the dashboard |
| `nextcandle backtest` | every rule and the ensemble on past candles |
| `nextcandle optimize` | walk-forward, out-of-sample numbers only |
| `nextcandle evaluate` | real AI calls on past candles vs rules and coin flip |
| `nextcandle fetch` | save candles to CSV |
| `nextcandle check` | config, data feed, clock, keys (never printed) |

## Limits

- The dashboard has no login. It binds to 127.0.0.1; don't expose it.
- The live loop captures the candle while it's still forming (10 s left). Backtests use the closed candle, so live results can differ a little.
- Free AI tiers are small and change without notice. When the budget runs out, the bot falls back to NO TRADE for AI calls.
- The keyless chain has been run for real (numbers in [docs/results.md](docs/results.md)). Z.ai has been run with a real free key. Gemini and Groq are covered by tests with mocked responses but haven't been run against a real key yet.
- Free keyless gateways can disappear or tighten limits at any time. When they do, the AI step just times out and the trade is skipped.
- Binance's public data hosts can be blocked in some countries. Every source sits behind `DataSource`, so you can swap one in.

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

The tests use recorded candles and mocked AI and exchange responses, so they run offline. They check that no rule or indicator looks ahead, the timeout path, the risk gate, fee maths, request signing, the walk-forward split and the dashboard API.

## Credits

Made by [@qyyur](https://t.me/qyyur). MIT license.

Strategy ideas belong to the educators linked in [docs/strategies.md](docs/strategies.md). This project isn't affiliated with any of them, with Google, Groq or Binance.
