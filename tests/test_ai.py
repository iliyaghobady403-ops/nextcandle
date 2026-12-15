import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from nextcandle.ai import GeminiPredictor, KeylessChainPredictor, MockPredictor, OpenAICompatPredictor, ai_status, make_predictor
from nextcandle.ai.gemini import SignalOut
from nextcandle.ai.openai_compat import parse_signal_json
from nextcandle.models import Signal


class FakeModels:
    def __init__(self, delay=0.0, out=None, exc=None):
        self.delay, self.out, self.exc, self.calls = delay, out, exc, []

    async def generate_content(self, model, contents, config):
        self.calls.append((model, contents, config))
        await asyncio.sleep(self.delay)
        if self.exc:
            raise self.exc
        return SimpleNamespace(parsed=self.out, text=self.out.model_dump_json() if self.out else "{}")


def fake_client(**kw):
    m = FakeModels(**kw)
    return SimpleNamespace(aio=SimpleNamespace(models=m)), m


async def test_gemini_structured_answer():
    c, m = fake_client(out=SignalOut(signal="BUY", confidence=0.81, reason="higher lows into the close"))
    p = GeminiPredictor("k", client=c)
    d = await p.predict(b"\x89PNG", {"x": 1}, 5)
    assert d.signal is Signal.BUY and d.confidence == 0.81 and d.source == "gemini"
    model, contents, config = m.calls[0]
    assert model == "gemini-3.5-flash-lite"
    assert config.response_mime_type == "application/json"
    assert len(contents) == 2  # image + prompt


async def test_gemini_late_answer_is_no_trade():
    c, _ = fake_client(delay=1.0, out=SignalOut(signal="SELL", confidence=0.9, reason="x"))
    p = GeminiPredictor("k", client=c, timeout_s=0.1)
    d = await p.predict(None, {}, 5)
    assert d.signal is Signal.NO_TRADE and d.timed_out


async def test_gemini_deadline_beats_timeout():
    c, _ = fake_client(delay=0.5, out=SignalOut(signal="SELL", confidence=0.9, reason="x"))
    p = GeminiPredictor("k", client=c, timeout_s=8)
    d = await p.predict(None, {}, 0.05)
    assert d.timed_out


async def test_gemini_error_and_budget():
    c, _ = fake_client(exc=RuntimeError("429 RESOURCE_EXHAUSTED"))
    p = GeminiPredictor("k", client=c, daily_budget=1)
    d = await p.predict(None, {}, 5)
    assert d.signal is Signal.NO_TRADE and "429" in d.error
    d2 = await p.predict(None, {}, 5)
    assert d2.error == "budget"


@pytest.mark.parametrize(
    "text,sig,conf",
    [
        ('{"signal":"BUY","confidence":0.7,"reason":"x"}', "BUY", 0.7),
        ('<think>hmm</think> sure: {"signal":"no trade","confidence":40,"reason":"chop"}', "NO_TRADE", 0.4),
        ('{"signal":"HOLD","confidence":0.2,"reason":""}', "NO_TRADE", 0.2),
    ],
)
def test_parse_signal_json(text, sig, conf):
    o = parse_signal_json(text)
    assert o.signal == sig and o.confidence == pytest.approx(conf)


def test_parse_signal_json_rejects_garbage():
    with pytest.raises(ValueError):
        parse_signal_json("I think it goes up")


async def test_groq_request_shape():
    seen = {}

    def handler(req: httpx.Request):
        seen["body"] = json.loads(req.content)
        seen["auth"] = req.headers["authorization"]
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"signal":"SELL","confidence":0.66,"reason":"lower high"}'}}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), headers={"Authorization": "Bearer test"})
    p = OpenAICompatPredictor("test", client=client)
    d = await p.predict(b"png", {"a": 1}, 5)
    assert d.signal is Signal.SELL and d.source == "groq"
    body = seen["body"]
    assert body["model"] == "qwen/qwen3.8-27b"
    assert body["response_format"] == {"type": "json_object"}
    assert body["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")


async def test_groq_http_error_is_no_trade():
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(429, text="rate limit")))
    d = await OpenAICompatPredictor("k", client=client).predict(None, {}, 5)
    assert d.signal is Signal.NO_TRADE and "429" in d.error


async def test_mock_predictor_follows_votes():
    d = await MockPredictor().predict(None, {"ensemble": {"score": -2}}, 1)
    assert d.signal is Signal.SELL


def test_ai_status_without_keys(settings, monkeypatch):
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "ZAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    ok, why = ai_status(settings)  # provider "auto" falls back to the keyless chain
    assert ok and "keyless" in why
    assert isinstance(make_predictor(settings), KeylessChainPredictor)
    settings.ai.allow_keyless = False
    assert ai_status(settings)[0] is False and make_predictor(settings) is None
    settings.ai.provider = "gemini"
    ok, why = ai_status(settings)
    assert not ok and "GEMINI_API_KEY" in why
    settings.ai.provider = "auto"
    monkeypatch.setenv("GROQ_API_KEY", "x")
    ok, why = ai_status(settings)
    assert ok and "qwen" in why
    assert isinstance(make_predictor(settings), OpenAICompatPredictor)
    monkeypatch.setenv("GEMINI_API_KEY", "y")
    assert ai_status(settings)[1].startswith("gemini")


def _mock_clients(monkeypatch, responses, seen):
    """Route every httpx.AsyncClient through a MockTransport; responses: host -> list of (code, text), last repeats."""
    real = httpx.AsyncClient

    def factory(**kw):
        proxy = kw.pop("proxy", None)

        def handler(req: httpx.Request):
            seen.append((req, proxy))
            seq = responses[req.url.host]
            code, content = seq.pop(0) if len(seq) > 1 else seq[0]
            if code == 200:
                return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
            return httpx.Response(code, text=content)

        return real(transport=httpx.MockTransport(handler), **kw)

    monkeypatch.setattr(httpx, "AsyncClient", factory)


OK_BUY = '{"signal":"BUY","confidence":0.7,"reason":"higher low"}'


async def test_keyless_chain_falls_through_and_sends_no_auth(monkeypatch):
    from nextcandle.ai.keyless import BLOCKRUN, KILO, OVH_VL

    seen = []
    _mock_clients(monkeypatch, {"ai-gateway.kilo.ai": [(429, "busy")], "blockrun.ai": [(200, OK_BUY)], "oai.endpoints.kepler.ai.cloud.ovh.net": [(500, "x")]}, seen)
    p = KeylessChainPredictor((KILO, BLOCKRUN, OVH_VL), timeout_s=5, proxies=())
    d = await p.predict(b"png", {"a": 1}, 8)
    await p.aclose()
    assert d.signal is Signal.BUY and d.source == "keyless" and d.model.startswith("blockrun:")
    assert [r.url.host for r, _ in seen] == ["ai-gateway.kilo.ai", "blockrun.ai"]
    assert all("authorization" not in r.headers for r, _ in seen)


async def test_keyless_429_rotates_through_proxies_and_sticks(monkeypatch):
    from nextcandle.ai.keyless import DEFAULT_CHAIN

    seen = []
    # direct IP exhausted, first proxy answers
    _mock_clients(monkeypatch, {"ai-gateway.kilo.ai": [(429, "Sign up for free to continue"), (200, OK_BUY)]}, seen)
    p = KeylessChainPredictor(DEFAULT_CHAIN, timeout_s=5, proxies=("http://127.0.0.1:1", "http://127.0.0.1:2"))
    assert p.chain[0].model == "nvidia/nemotron-3.5-super-vl:free"
    d = await p.predict(b"png", {}, 8)
    assert d.signal is Signal.BUY and d.model == "kilo-vl:nvidia/nemotron-3.5-super-vl:free via proxy 1"
    assert [px for _, px in seen] == [None, "http://127.0.0.1:1"]
    d = await p.predict(b"png", {}, 8)  # sticky: goes straight to the proxy that worked
    await p.aclose()
    assert [px for _, px in seen][-1] == "http://127.0.0.1:1" and len(seen) == 3


async def test_keyless_chain_all_down_is_no_trade(monkeypatch):
    from nextcandle.ai.keyless import BLOCKRUN, KILO

    _mock_clients(monkeypatch, {"ai-gateway.kilo.ai": [(429, "busy")], "blockrun.ai": [(429, "busy")]}, [])
    p = KeylessChainPredictor((KILO, BLOCKRUN), timeout_s=5, proxies=())
    d = await p.predict(None, {}, 8)
    await p.aclose()
    assert d.signal is Signal.NO_TRADE and "kilo" in d.error and not d.timed_out


async def test_keyless_out_of_time_counts_as_late():
    p = KeylessChainPredictor(timeout_s=5)
    d = await p.predict(None, {}, 0.5)  # under 1 s left: no backend is even tried
    assert d.signal is Signal.NO_TRADE and d.timed_out
    await p.aclose()


async def test_zai_comes_after_keyless_with_bearer_and_busy_retry(settings, monkeypatch):
    import json as _json

    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ZAI_API_KEY", "zk")
    assert ai_status(settings)[1].startswith("zai: kilo super-vl")
    monkeypatch.delenv("NEXTCANDLE_KEYLESS_PROXIES", raising=False)
    seen = []
    busy = (429, '{"error":{"code":"1305","message":"overloaded"}}')
    _mock_clients(monkeypatch, {"ai-gateway.kilo.ai": [(429, "x")], "blockrun.ai": [(429, "x")], "oai.endpoints.kepler.ai.cloud.ovh.net": [(429, "x")],
                                "api.z.ai": [busy, (200, '{"signal":"SELL","confidence":0.66,"reason":"lower high"}')]}, seen)
    p = make_predictor(settings)
    assert isinstance(p, KeylessChainPredictor) and p.name == "zai"
    assert [b.name for b in p.chain] == ["kilo-vl", "kilo", "blockrun", "ovh", "zai", "zai-text"]
    d = await p.predict(b"png", {"a": 1}, 9.7)
    await p.aclose()
    assert d.signal is Signal.SELL and d.source == "zai" and d.model.startswith("zai:glm-4.6v-flash")
    reqs = [r for r, _ in seen]
    hosts = [r.url.host for r in reqs]
    assert hosts[-2:] == ["api.z.ai", "api.z.ai"]  # one retry on 1305
    assert reqs[-1].headers["authorization"] == "Bearer zk" and all("authorization" not in r.headers for r in reqs[:-2])
    body = _json.loads(reqs[-1].content)
    assert body["model"] == "glm-4.6v-flash" and body["max_completion_tokens"] >= 1500
    assert body["thinking"] == {"type": "disabled"} and "response_format" not in body and "reasoning_effort" not in body


def test_zai_chain_skipped_without_key(monkeypatch):
    from nextcandle.ai.keyless import ZAI_CHAIN

    monkeypatch.delenv("ZAI_API_KEY", raising=False)
    p = KeylessChainPredictor(ZAI_CHAIN, proxies=())
    assert [b.name for b in p.chain] == ["kilo-vl", "kilo", "blockrun", "ovh"]


def test_parse_fenced_json_reply():
    from nextcandle.ai.openai_compat import parse_signal_json

    out = parse_signal_json('```json\n{"signal": "BUY", "confidence": 0.8, "reason": "x"}\n```')
    assert out.signal == "BUY" and out.confidence == 0.8
