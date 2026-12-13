"""Provider boundary. The usage ledger excludes prompts, credentials and model output."""
import json
import os
import random
import re
import threading
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlparse

import requests

DEFAULTS = {"PRIMARY_MODEL": "gpt-5.4-mini", "FAST_MODEL": "gpt-5.4-nano",
            "AUDITOR_MODEL": "gpt-5.4", "VLM_MODEL": "gpt-5.4-mini"}
GROQ_DEFAULTS = {"PRIMARY_MODEL": "openai/gpt-oss-120b", "FAST_MODEL": "openai/gpt-oss-20b",
                 "AUDITOR_MODEL": "openai/gpt-oss-120b", "VLM_MODEL": "qwen/qwen3.8-27b"}
# Standard USD per million uncached input, cached input, output tokens.
RATES = {"gpt-5.4-mini": ("0.75", "0.075", "4.50"),
         "gpt-5.4-nano": ("0.20", "0.02", "1.25"), "gpt-5.4": ("2.50", "0.25", "15")}
GROQ_RATES = {"openai/gpt-oss-120b": ("0.33", "0.165", "0.71"),
              "openai/gpt-oss-20b": ("0.17", "0.085", "0.36"),
              "qwen/qwen3.8-27b": ("0.80", "0.40", "4.00")}
ENDPOINTS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "groq": "https://api.groq.com/openai/v1",
}
_LOCK = threading.Lock()


def _json_object(content):
    if not isinstance(content, str):
        raise ValueError("expected model JSON text")
    # Some vision models wrap an otherwise valid object in a Markdown fence.
    fence = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", content, re.I | re.S)
    return json.loads(fence[1] if fence else content)


def model_name(role):
    if role not in DEFAULTS:
        raise ValueError(f"unknown model role {role}")
    model = os.getenv(role)
    if model:
        return model
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    if provider == "groq":
        return GROQ_DEFAULTS[role]
    if provider != "openai":
        raise ValueError(f"set {role} for the selected provider")
    return DEFAULTS[role]


def _candidates(role):
    """Ordered configured Gemini, Groq, then OpenRouter routes for a role."""
    names = [os.getenv(role, "gemini-3.8-flash")]
    names.extend(x.strip() for x in os.getenv("GEMINI_FALLBACK_MODELS",
                   "gemini-3.5-flash-lite,gemini-3.1-flash-lite").split(",") if x.strip())
    routes = [("gemini", n) for n in dict.fromkeys(names)]
    routes += [("groq", os.getenv("GROQ_" + role, GROQ_DEFAULTS[role]))] if os.getenv("GROQ_API_KEY") else []
    routes += [("openrouter", n.strip()) for n in os.getenv("OPENROUTER_" + role,
                 "meta/muse-ember-1.1:free,nvidia/nemotron-3.5-super-vl:free").split(",")
               if n.strip() and os.getenv("OPENROUTER_API_KEY")]
    return routes


def _account(usage, rates):
    if "input_tokens" in usage:
        cached = usage.get("cache_read_input_tokens", 0)
        written = usage.get("cache_creation_input_tokens", 0)
        incoming = usage["input_tokens"] + cached + written
        outgoing = usage["output_tokens"]
    else:
        incoming, outgoing = usage["prompt_tokens"], usage["completion_tokens"]
        details = usage.get("prompt_tokens_details") or {}
        cached, written = details.get("cached_tokens", 0), details.get("cache_write_tokens", 0)
    if min(cached, written, outgoing, incoming - cached - written) < 0:
        raise ValueError("invalid provider usage")
    if usage.get("cost") is not None:
        cost, basis = Decimal(str(usage["cost"])), "provider"
    elif rates:
        inp, hit, out, *write = (Decimal(str(n)) for n in rates)
        if written and not write:
            raise ValueError("add cache write price to LLM_PRICES_JSON")
        cost = ((incoming - cached - written) * inp + cached * hit + outgoing * out
                + written * (write[0] if write else 0)) / 1_000_000
        basis = "estimated"
    else:
        raise ValueError("missing usage.cost and LLM_PRICES_JSON for selected provider")
    return dict(input_tokens=incoming, output_tokens=outgoing, cached_tokens=cached,
                cache_write_tokens=written, total_tokens=incoming + outgoing,
                cost_usd=str(cost), cost_basis=basis)


def _anthropic_payload(model, system, prefix, prompt, images, tools):
    instructions = system if tools else system + "\nRespond with one JSON object and no Markdown."
    blocks = [{"type": "text", "text": instructions}]
    if prefix:
        blocks.append({"type": "text", "text": prefix})
    blocks[-1]["cache_control"] = {"type": "ephemeral"}
    content = [{"type": "text", "text": prompt}]
    for label, uri in images:
        header, data = uri.split(",", 1)
        source = {"type": "base64", "media_type": header.removeprefix("data:").split(";")[0], "data": data}
        content.extend([{"type": "text", "text": label}, {"type": "image", "source": source}])
    payload = dict(model=model, system=blocks, max_tokens=4096,
                   messages=[{"role": "user", "content": content}])
    if tools:
        payload["tools"] = [{"name": f["name"], "description": f.get("description", ""),
                             "input_schema": f["parameters"]} for f in (t["function"] for t in tools)]
    return payload


def _anthropic_message(body):
    text = "".join(b["text"] for b in body["content"] if b["type"] == "text")
    calls = [dict(id=b["id"], type="function",
                  function=dict(name=b["name"], arguments=json.dumps(b["input"])))
             for b in body["content"] if b["type"] == "tool_use"]
    return dict(role="assistant", content=text, tool_calls=calls)


def _anthropic_history(messages, history):
    """Convert assistant calls and their matching results to Messages API blocks."""
    for item in history:
        if item["role"] == "assistant":
            blocks = [{"type": "text", "text": item["content"]}] if item.get("content") else []
            for call in item.get("tool_calls", []):
                fn = call["function"]
                blocks.append(dict(type="tool_use", id=call["id"], name=fn["name"],
                                   input=json.loads(fn["arguments"])))
            messages.append(dict(role="assistant", content=blocks))
        elif item["role"] == "tool":
            if messages[-1]["role"] != "user":
                messages.append(dict(role="user", content=[]))
            messages[-1]["content"].append(dict(type="tool_result", tool_use_id=item["tool_call_id"],
                                                content=item["content"]))
        else:
            messages.append(item)


class LLM:
    def __init__(self, ledger, *, concurrency=4, retries=3):
        self.provider = os.getenv("LLM_PROVIDER", "groq").lower()
        base = os.getenv("LLM_BASE_URL") or ENDPOINTS.get(self.provider)
        if not base or urlparse(base).scheme != "https" or not urlparse(base).hostname:
            raise ValueError("set LLM_BASE_URL to a trusted HTTPS API base")
        self.anthropic = self.provider == "anthropic"
        self.url = base.rstrip("/") + ("/messages" if self.anthropic else "/chat/completions")
        self.rates = dict(RATES) if self.url == "https://api.openai.com/v1/chat/completions" else {}
        if self.provider == "groq":
            self.rates.update(GROQ_RATES)
        self.rates.update(json.loads(os.getenv("LLM_PRICES_JSON", "{}")))
        key_var = self.provider.upper() + "_API_KEY"
        key = os.getenv("LLM_API_KEY")
        if base.rstrip("/") == ENDPOINTS.get(self.provider):
            key = key or os.getenv(key_var)
        if not key:
            raise ValueError(f"set LLM_API_KEY or {key_var} for the default endpoint")
        self.headers = ({"x-api-key": key, "anthropic-version": "2023-06-01"} if self.anthropic
                        else {"Authorization": "Bearer " + key})
        if concurrency < 1 or retries < 0:
            raise ValueError("invalid concurrency or retry limit")
        self.ledger = Path(ledger)
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        self.slots = threading.BoundedSemaphore(concurrency)
        self.retries = retries

    def _log(self, event):
        with _LOCK, self.ledger.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n")

    def _payload(self, model, system, prefix, prompt, images, tools):
        if self.anthropic:
            return _anthropic_payload(model, system, prefix, prompt, images, tools)
        if not tools:
            system += "\nRespond with one JSON object."
        messages = [{"role": "system", "content": system}]
        if prefix:
            messages.append({"role": "user", "content": prefix})
        if self.provider == "openrouter" and model.startswith("anthropic/"):
            messages[-1]["content"] = [{"type": "text", "text": messages[-1]["content"],
                                       "cache_control": {"type": "ephemeral"}}]
        content = [{"type": "text", "text": prompt}]
        for label, uri in images:
            content.extend([{"type": "text", "text": label},
                            {"type": "image_url", "image_url": {"url": uri}}])
        messages.append({"role": "user", "content": content})
        payload = {"model": model, "messages": messages}
        if tools:
            payload["tools"] = tools
        else:
            payload["response_format"] = {"type": "json_object"}
        if self.provider == "openrouter" and model.endswith(":free"):
            payload["temperature"] = 0
            payload["max_tokens"] = 8192
            payload["reasoning"] = ({"effort": "low", "exclude": True}
                                    if model.startswith("meta/") and not images else {"enabled": False})
            # Restrict failover to free routes with the required capabilities.
            alternatives = ["nvidia/nemotron-3.5-super-vl:free", "meta/muse-ember-1.1:free",
                            "google/gemma-4-31b-it:free"]
            if tools:
                alternatives.insert(0, "nvidia/nemotron-3-ultra-550b-a55b:free")
            payload["models"] = [m for m in alternatives if m != model][:2]
        elif model.startswith("gpt-5"):
            payload["reasoning_effort"] = "low"
        elif self.provider != "openrouter":
            payload["temperature"] = 0
        if self.provider == "groq":
            payload.pop("response_format", None)
            payload.pop("temperature", None)
            payload.pop("reasoning_effort", None)
        return payload

    def complete(self, case_id, role, system, prompt, *, prefix="", images=(), tools=None, history=(),
                 batch_ids=None, batch_id=None):
        """Keep static system, schemas and shared brief before case-specific text for prefix reuse."""
        model = model_name(role)
        payload = self._payload(model, system, prefix, prompt, images, tools)
        if self.anthropic:
            _anthropic_history(payload["messages"], history)
        else:
            payload["messages"].extend(history)
            if tools:
                payload["tool_choice"] = "required"
        primary_provider, primary_url, primary_headers = self.provider, self.url, self.headers
        candidates = _candidates(role) if os.getenv("LLM_FALLBACK", "1") == "1" else [(self.provider, model)]
        errors, auth_failures = [], 0
        for provider, candidate in candidates:
            key = os.getenv(provider.upper() + "_API_KEY")
            if not key:
                continue
            self.provider = provider
            self.anthropic = provider == "anthropic"
            self.url = ENDPOINTS[provider].rstrip("/") + "/chat/completions"
            self.headers = {"Authorization": "Bearer " + key}
            model = candidate
            self.rates = {**GROQ_RATES} if provider == "groq" else {}
            self.rates.update(json.loads(os.getenv("LLM_PRICES_JSON", "{}")))
            payload = self._payload(model, system, prefix, prompt, images, tools)
            payload["messages"].extend(history)
            if tools:
                payload["tool_choice"] = "required"
            failed = False
            for attempt in range(self.retries + 1):
                event = dict(case_id=case_id, role=role, provider=provider, model=model,
                         attempt=attempt + 1, time=datetime.now(timezone.utc).isoformat())
                if batch_ids:
                    event.update(case_ids=batch_ids, batch_id=batch_id)
                start = time.monotonic()
                retryable = False
                try:
                    with self.slots:
                        response = requests.post(self.url, json=payload, timeout=(10, 120),
                                                 headers=self.headers,
                                                 allow_redirects=False)
                    event["http_status"] = response.status_code
                    retryable = response.status_code in (408, 409, 429) or response.status_code >= 500
                    if response.status_code == 429:
                        headers = getattr(response, "headers", {})
                        retry_after = headers.get("Retry-After")
                        event["rate_remaining"] = headers.get("X-RateLimit-Remaining")
                        event["rate_reset"] = headers.get("X-RateLimit-Reset")
                        if retry_after:
                            try:
                                event["retry_after_seconds"] = max(0, float(retry_after))
                            except ValueError:
                                pass
                    if not 200 <= response.status_code < 300:
                        if self.provider == "openrouter":
                            try:
                                error = response.json()["error"]
                                details = error.get("metadata", {})
                                event["error_code"] = error.get("code")
                                event["error_type"] = details.get("error_type")
                                event["upstream"] = details.get("provider_name")
                            except (KeyError, AttributeError, ValueError, TypeError):
                                pass
                        raise RuntimeError(f"model provider HTTP {response.status_code}")
                    body = response.json()
                    event.update(response_id=body.get("id"), resolved_model=body.get("model", model))
                    usage = body["usage"]
                    event["usage"] = usage
                    event.update(_account(usage, self.rates.get(model)))
                    message = _anthropic_message(body) if self.anthropic else body["choices"][0]["message"]
                    if not self.anthropic:
                        event["finish_reason"] = body["choices"][0].get("finish_reason")
                        # A routed fallback can exhaust its entire allowance on reasoning.
                        if (self.provider == "openrouter" and model.endswith(":free")
                                and event["finish_reason"] == "length"
                                and not message.get("content") and not message.get("tool_calls")):
                            retryable = "effort" in payload.get("reasoning", {})
                            payload = dict(payload, reasoning={"enabled": False})
                            raise ValueError("empty response at token limit")
                    result = message if tools else _json_object(message["content"])
                    if not isinstance(result, dict):
                        raise ValueError("expected a JSON object")
                    event["ok"] = True
                    self.provider, self.url, self.headers = primary_provider, primary_url, primary_headers
                    return result
                except Exception as exc:
                    event.update(ok=False, error=type(exc).__name__)
                    auth = event.get("http_status") == 401 or "invalid api key" in str(exc).lower()
                    auth_failures += bool(auth)
                    errors.append(f"{provider}/{model}: HTTP {event.get('http_status', type(exc).__name__)}")
                    failed = True
                    if not (retryable or isinstance(exc, (requests.Timeout, requests.ConnectionError))):
                        break
                    if attempt >= self.retries:
                        break
                finally:
                    event["latency_ms"] = round((time.monotonic() - start) * 1000)
                    self._log(event)
                time.sleep(max(event.get("retry_after_seconds", 0), 2 ** attempt + random.random()))
            if failed:
                continue
        self.provider, self.url, self.headers = primary_provider, primary_url, primary_headers
        if errors:
            raise RuntimeError("All configured model routes failed. API key may be invalid or expired. " + "; ".join(errors))
        raise RuntimeError("No configured Gemini, Groq, or OpenRouter API keys/models are available")
