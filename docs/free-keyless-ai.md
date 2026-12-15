# Free keyless AI backends for nextcandle (tested 15 Dec 2026)

Module: `nextcandle/ai/keyless.py`. Wired in: `ai.provider = "keyless"` (or `--ai-provider keyless`), and it's what `provider = "auto"` (the default) falls back to when no `GEMINI_API_KEY` / `GROQ_API_KEY` is set. Turn it off with `ai.allow_keyless = false`.

## Working now, no account and no key

| backend | endpoint | model | vision | latency (real nextcandle chart) | reliability |
|---|---|---|---|---|---|
| Kilo Gateway (first) | https://ai-gateway.kilo.ai/api/v1 | nvidia/nemotron-3.5-super-vl:free (120B) | yes | 1.7-3.5 s with `reasoning_effort: none` | primary; with reasoning on it needs >1000 tokens and ~8 s |
| Kilo Gateway (text) | same | nvidia/nemotron-3-ultra-550b-a55b:free | no | 1.5-7.4 s | not in the default chain (text only) |
| Kilo Gateway | https://ai-gateway.kilo.ai/api/v1 | nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free | yes | 1.1-2.6 s (one 5.3 s outlier) | best: 6/6 then 3/3 ok; 200 req/h per IP anonymous |
| BlockRun | https://blockrun.ai/api/v1 | nvidia/nemotron-3-nano-omni-30b-a3b-reasoning | yes | 2.0-3.2 s | 4/6 ok, rest HTTP 429 "free capacity exhausted"; 10/min, 100/h |
| OVHcloud AI Endpoints | https://oai.endpoints.kepler.ai.cloud.ovh.net/v1 | qwen3-vl-30b-a3b, Qwen2.5-VL-72B-Instruct | yes | 1.3-2.2 s when it answers | mostly HTTP 429 from this box and both proxies; last resort |
| Pollinations classic | https://text.pollinations.ai/openai | openai (gpt-6-luna-classic) | no, text only | 0.2-5 s | ok for text fallback |

Gotcha: send NO Authorization header to the keyless endpoints. A dummy bearer makes Kilo answer
401 INVALID_TOKEN and OVHcloud 403. `OpenAICompatPredictor` always adds the header, so pass it a
client created without auth headers (as `KeylessChainPredictor` does).

GitHub Models: retired by GitHub (the docs say the inference API is no longer available to any
customer); models.github.ai answers every request with plain "OK". Not usable.

Kilo's ~200 requests/hour per IP is shared by all its free models. Once it's used up Kilo answers 429 PROMOTION_MODEL_LIMIT_REACHED ("Sign up for free to continue"). Set `NEXTCANDLE_KEYLESS_PROXIES` to a comma-separated list of HTTP proxies and the chain retries a 429 through the next one. The route that worked is reused, and the direct route is tried again after 30 minutes.

## Z.ai free tier (needs a free key, provider `zai`)

Base `https://api.z.ai/api/paas/v4`, `POST /chat/completions`, Bearer `ZAI_API_KEY`.

| model | vision | measured 15 Dec 2026 |
|---|---|---|
| glm-4.6v-flash | yes | 3.5 s with `thinking: {"type": "disabled"}` when it answers; HTTP 429 code 1305 "overloaded" on 15 of 16 spaced tries |
| glm-4.5-flash | no, text | ~3-6 s, answers reliably |

glm-4.6v-flash is a reasoning model: with thinking on, the JSON only comes after `reasoning_content`, so `max_tokens` must be 1500 or more (the bot sends 1500 and turns thinking off anyway). On other runs the flash models took 35-63 s, so for `provider = "zai"` the chain is kilo super-vl > kilo nano-omni > blockrun > ovh > glm-4.6v-flash (one retry on 429 if 4 s are still left) > glm-4.5-flash. The keyless part drops out with `allow_keyless = false`.

## Usage

```python
from nextcandle.ai.keyless import KeylessChainPredictor
p = KeylessChainPredictor()            # kilo -> blockrun -> ovh, 8 s budget
d = await p.predict(png_bytes, market, deadline_s=8)
```

The engine gives it the same deadline as any provider: `min(ai.timeout_seconds, capture.lead_seconds - 0.3)`. A backend is only tried while at least a second is left; a decision that misses the deadline counts as late and the candle is skipped.
