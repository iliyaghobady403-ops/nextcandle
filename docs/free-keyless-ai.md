# Free keyless AI backends for nextcandle (tested 15 Dec 2026)

Module: `nextcandle/ai/keyless.py`. Wired in: `ai.provider = "keyless"` (or `--ai-provider keyless`), and it's what `provider = "auto"` (the default) falls back to when no `GEMINI_API_KEY` / `GROQ_API_KEY` is set. Turn it off with `ai.allow_keyless = false`.

## Working now, no account and no key

| backend | endpoint | model | vision | latency (real nextcandle chart) | reliability |
|---|---|---|---|---|---|
| Kilo Gateway | https://ai-gateway.kilo.ai/api/v1 | nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free | yes | 1.1-2.6 s (one 5.3 s outlier) | best: 6/6 then 3/3 ok; 200 req/h per IP anonymous |
| BlockRun | https://blockrun.ai/api/v1 | nvidia/nemotron-3-nano-omni-30b-a3b-reasoning | yes | 2.0-3.2 s | 4/6 ok, rest HTTP 429 "free capacity exhausted"; 10/min, 100/h |
| OVHcloud AI Endpoints | https://oai.endpoints.kepler.ai.cloud.ovh.net/v1 | qwen3-vl-30b-a3b, Qwen2.5-VL-72B-Instruct | yes | 1.3-2.2 s when it answers | mostly HTTP 429 from this box and both proxies; last resort |
| Pollinations classic | https://text.pollinations.ai/openai | openai (gpt-6-luna-classic) | no, text only | 0.2-5 s | ok for text fallback |

Gotcha: send NO Authorization header to the keyless endpoints. A dummy bearer makes Kilo answer
401 INVALID_TOKEN and OVHcloud 403. `OpenAICompatPredictor` always adds the header, so pass it a
client created without auth headers (as `KeylessChainPredictor` does).

GitHub Models: retired by GitHub (the docs say the inference API is no longer available to any
customer); models.github.ai answers every request with plain "OK". Not usable.

## Usage

```python
from nextcandle.ai.keyless import KeylessChainPredictor
p = KeylessChainPredictor()            # kilo -> blockrun -> ovh, 8 s budget
d = await p.predict(png_bytes, market, deadline_s=8)
```

The engine gives it the same deadline as any provider: `min(ai.timeout_seconds, capture.lead_seconds - 0.3)`. A backend is only tried while at least a second is left; a decision that misses the deadline counts as late and the candle is skipped.
