import json
from types import SimpleNamespace

import pytest

from llm import LLM
from tools import get_case_dossier, inspect_creative
from tools.dossier import requests


def test_accounting_and_retry(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_API_KEY", "fake-unit-test-secret")
    monkeypatch.setenv("LLM_BASE_URL", "https://unit.invalid/v1")
    monkeypatch.setenv("PRIMARY_MODEL", "unit")
    monkeypatch.setenv("LLM_PRICES_JSON", '{"unit":[2,0.5,8]}')
    calls = []
    usage = {"prompt_tokens": 100, "completion_tokens": 30, "prompt_tokens_details": {"cached_tokens": 40}}

    def post(url, **kwargs):
        assert url == "https://unit.invalid/v1/chat/completions"
        calls.append(kwargs["json"])
        if len(calls) == 1:
            return SimpleNamespace(status_code=429)
        return SimpleNamespace(status_code=200, json=lambda: {
            "id": "unit", "usage": usage, "choices": [{"message": {"content": '{"plan":1}'}}]})

    monkeypatch.setattr("llm.requests.post", post)
    monkeypatch.setattr("llm.time.sleep", lambda _: None)
    ledger = tmp_path / "usage.jsonl"
    client = LLM(ledger)
    assert client.complete("x", "PRIMARY_MODEL", "system", "question", prefix="brief") == {"plan": 1}
    assert calls[0] == calls[1]
    assert calls[0]["messages"][1]["content"] == "brief"
    text = ledger.read_text(encoding="utf-8")
    assert "fake-unit-test-secret" not in text
    events = list(map(json.loads, text.splitlines()))
    assert [e["ok"] for e in events] == [False, True]
    assert events[-1]["cached_tokens"] == 40
    assert float(events[-1]["cost_usd"]) == 0.00038


def test_openrouter_empty_fallback_retries_without_reasoning(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setenv("PRIMARY_MODEL", "meta/test:free")
    monkeypatch.setattr("llm.time.sleep", lambda _: None)
    attempts = []

    def post(url, *, json, **kwargs):
        attempts.append(json["reasoning"])
        first = len(attempts) == 1
        body = dict(usage=dict(prompt_tokens=90, completion_tokens=8192 if first else 5, cost=0),
                    choices=[dict(finish_reason="length" if first else "stop",
                                  message=dict(content="" if first else '{"ok":true}'))])
        return SimpleNamespace(status_code=200, json=lambda: body)

    monkeypatch.setattr("llm.requests.post", post)
    ledger = tmp_path / "usage.jsonl"
    assert LLM(ledger).complete("x", "PRIMARY_MODEL", "system", "prompt")["ok"]
    assert attempts == [{"effort": "low", "exclude": True}, {"enabled": False}]
    events = list(map(json.loads, ledger.read_text().splitlines()))
    assert [x["ok"] for x in events] == [False, True]
    assert sum(x["output_tokens"] for x in events) == 8197


@pytest.mark.parametrize("provider", [None, "groq"])
def test_groq_adapter_and_cached_pricing(monkeypatch, tmp_path, provider):
    from llm import model_name
    if provider:
        monkeypatch.setenv("LLM_PROVIDER", provider)
    else:
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test-secret")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    for role in ("PRIMARY_MODEL", "FAST_MODEL", "AUDITOR_MODEL", "VLM_MODEL"):
        monkeypatch.delenv(role, raising=False)
    assert [model_name(x) for x in ("PRIMARY_MODEL", "FAST_MODEL", "AUDITOR_MODEL", "VLM_MODEL")] == ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
    def post(url, *, json, headers, **kwargs):
        assert url == "https://api.groq.com/openai/v1/chat/completions"
        assert headers["Authorization"] == "Bearer test-secret"
        assert not {"temperature", "response_format", "reasoning_effort"} & json.keys()
        return SimpleNamespace(status_code=200, json=lambda: {"usage": {"prompt_tokens":100,"completion_tokens":10,"prompt_tokens_details":{"cached_tokens":40}},"choices":[{"message":{"content":"{\"ok\":true}"}}]})
    monkeypatch.setattr("llm.requests.post",post)
    client=LLM(tmp_path/"usage.jsonl")
    assert client.complete("case","FAST_MODEL","s","p")["ok"]
    row=json.loads((tmp_path/"usage.jsonl").read_text())
    assert float(row["cost_usd"]) == pytest.approx((60*.17+40*.085+10*.36)/1e6)
    assert "test-secret" not in json.dumps(row)


def test_groq_retry_after(monkeypatch,tmp_path):
    monkeypatch.setenv("LLM_PROVIDER","groq"); monkeypatch.setenv("GROQ_API_KEY","test")
    calls=[]; sleeps=[]
    def post(*a,**k):
        calls.append(1)
        if len(calls)==1: return SimpleNamespace(status_code=429,headers={"Retry-After":"7.5"})
        return SimpleNamespace(status_code=200,headers={},json=lambda:{"usage":{"prompt_tokens":1,"completion_tokens":1},"choices":[{"message":{"content":"{\"ok\":true}"}}]})
    monkeypatch.setattr("llm.requests.post",post); monkeypatch.setattr("llm.time.sleep",sleeps.append)
    assert LLM(tmp_path/"u.jsonl").complete("c","PRIMARY_MODEL","s","p")["ok"]
    assert sleeps==[7.5]


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini", "openrouter"])
def test_provider_keys_and_usage(monkeypatch, tmp_path, provider):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", provider.capitalize())
    monkeypatch.setenv(provider.upper() + "_API_KEY", "test-only-key")
    monkeypatch.setenv("FAST_MODEL", "unit")
    monkeypatch.setenv("LLM_PRICES_JSON", '{"unit":[2,0.5,8,2.5]}')

    def post(url, *, headers, json, **kwargs):
        assert json["model"] == "unit"
        if provider == "anthropic":
            assert headers["x-api-key"] == "test-only-key"
            assert json["system"][-1]["cache_control"] == {"type": "ephemeral"}
            assert json["system"][-1]["text"] == "brief"
            assert json["messages"][-1]["content"][-1]["type"] == "image"
            body = dict(content=[dict(type="text", text='{"success":true}')],
                        usage=dict(input_tokens=55, cache_read_input_tokens=40,
                                   cache_creation_input_tokens=5, output_tokens=30))
        else:
            assert headers["Authorization"] == "Bearer test-only-key"
            body = dict(choices=[dict(message=dict(content='{"success":true}'))],
                        usage=dict(prompt_tokens=100, completion_tokens=30, cost=0.002))
        return SimpleNamespace(status_code=200, json=lambda: body)

    monkeypatch.setattr("llm.requests.post", post)
    ledger = tmp_path / "usage.jsonl"
    result = LLM(ledger).complete("request", "FAST_MODEL", "system", "prompt", prefix="brief",
                                  images=[("Slide 1", "data:image/jpeg;base64,AA==")])
    assert result["success"]
    raw = ledger.read_text(encoding="utf-8")
    assert "test-only-key" not in raw
    event = json.loads(raw)
    assert event["provider"] == provider and event["total_tokens"] == 130
    if provider == "anthropic":
        assert float(event["cost_usd"]) == 0.0003825
        assert event["cache_write_tokens"] == 5
    else:
        assert event["cost_basis"] == "provider" and float(event["cost_usd"]) == 0.002


def test_custom_endpoint_does_not_inherit_provider_key(monkeypatch, tmp_path):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "unit-secret")
    monkeypatch.setenv("LLM_BASE_URL", "https://custom.invalid/v1")
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        LLM(tmp_path / "mock.jsonl")


def test_carousel_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("VLM_MODEL", "qwen/qwen3.8-27b")
    campaigns = set()
    calls = []

    def complete(*args, images):
        assert len(images) <= 3
        calls.append([label for label, _ in images])
        return {"observations": [{"label": k, "detail": "unit test"} for k, _ in images]}

    for request in requests().values():
        if request["campaign_id"] in campaigns:
            continue
        campaigns.add(request["campaign_id"])
        d = get_case_dossier(request["case_id"])
        for ad in d.ads.values():
            slides = (ad["media_path"] or "").splitlines()
            if len(slides) < 2:
                continue
            client = SimpleNamespace(complete=complete)
            first = inspect_creative(d, ad["ad_id"], client, cache_dir=tmp_path)
            second = inspect_creative(d, ad["ad_id"], client, cache_dir=tmp_path)
            assert first == second
            assert len(calls) == (len(slides) + 2) // 3
            assert len(first["vision"]["observations"]) == len(slides)
            assert all(path in d.sources for path in slides)
            old = len(calls)
            inspect_creative(d, ad["ad_id"], client, cache_dir=tmp_path, required_detail="signed offer")
            assert len(calls) > old
            return
    pytest.fail("expected carousel in released catalog")


def test_fenced_vision_json():
    from llm import _json_object
    fence = chr(96) * 3
    assert _json_object(fence + 'json\n{"ok":true}\n' + fence) == {"ok": True}
    with pytest.raises(ValueError):
        _json_object('prose {"ok":true}')


def test_video_segments_and_mismatch_guard(monkeypatch, tmp_path):
    from schema import validate_row
    from tools import submit_plan
    from tools.dossier import DATA
    import csv

    monkeypatch.setenv("VLM_MODEL", "mock-vision")
    with (DATA / "sample_output.csv").open(encoding="utf-8-sig", newline="") as stream:
        plan = validate_row(next(csv.DictReader(stream)))
    d = get_case_dossier(plan.case_id)
    ad = next(a.ad_variant_id for a in plan.allocations_json
              if d.ads[a.ad_variant_id]["media_path"].endswith(".mp4"))

    def inspect(*args, images):
        assert all(label.startswith("Frame ") and uri.startswith("data:image/jpeg") for label, uri in images)
        assert len(images) >= 3
        return dict(matches_requirement=False,
                    observations=[dict(label=images[0][0], detail="contradictory cue")])

    result = inspect_creative(d, ad, SimpleNamespace(complete=inspect), cache_dir=tmp_path,
                              required_detail="required visible cue")
    assert result["segments"] and result["mismatch"]
    with pytest.raises(ValueError, match="contradicts"):
        submit_plan(plan, d)
