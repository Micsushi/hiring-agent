import json
from datetime import UTC, datetime

import pytest
import requests

from models import OpenAICompatibleProvider
from pdf import PDFHandler


@pytest.fixture
def chat(monkeypatch):
    responses = []
    calls = []
    sleeps = []

    def post(*args, **kwargs):
        calls.append((args, kwargs))
        return responses.pop(0)

    monkeypatch.setattr("requests.post", post)
    monkeypatch.setattr("time.sleep", sleeps.append)
    monkeypatch.setattr("time.time", lambda: 1445412420.25)
    monkeypatch.setattr("random.uniform", lambda low, high: low)
    provider = OpenAICompatibleProvider("https://provider.invalid/v1")

    def run(*results):
        for status, hint in results:
            response = requests.Response()
            response.status_code = status
            response.url = "https://provider.invalid/v1/chat/completions"
            if hint is not None:
                response.headers["retry-after"] = hint
            response._content = json.dumps(
                {"choices": [{"message": {"content": "ok"}}]}
            ).encode()
            responses.append(response)
        return provider.chat("test-model", [])

    return run, calls, sleeps


@pytest.mark.parametrize(
    ("hint", "jitter", "expected"),
    [
        ("100", "low", 100.0),
        ("119", "high", 120.0),
        ("120", "high", 120.0),
        ("0", "high", 0.0),
        ("0.001", "low", 0.01),
        ("Wed, 21 Oct 2015 07:28:01 GMT", "low", 60.75),
        ("Wednesday, 21-Oct-15 07:28:01 GMT", "low", 60.75),
        ("Wed Oct 21 07:28:01 2015", "low", 60.75),
        ("Wed, 21 Oct 2015 07:26:59 GMT", "high", 0.0),
    ],
)
def test_retry_honors_server_minimum_and_cap(chat, monkeypatch, hint, jitter, expected):
    if jitter == "high":
        monkeypatch.setattr("random.uniform", lambda low, high: high)
    run, calls, sleeps = chat

    assert run((429, hint), (200, None)) == {
        "message": {"role": "assistant", "content": "ok"}
    }
    assert len(calls) == 2
    assert sleeps == [expected]


@pytest.mark.parametrize(
    "hint",
    [
        "121",
        "120.0000000000000001",
        "9" * 400,
        "Wed, 21 Oct 2015 07:30:00 GMT",
    ],
    ids=["seconds", "fraction-above-cap", "huge-seconds", "http-date"],
)
def test_over_budget_retains_429_without_sleep_or_retry(chat, hint):
    run, calls, sleeps = chat

    with pytest.raises(requests.HTTPError, match="Retry-After exceeds") as error:
        run((429, hint), (200, None))

    assert error.value.response.status_code == 429
    assert len(calls) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    "hint",
    [
        None,
        "",
        "invalid",
        "-1",
        "NaN",
        "Infinity",
        "Wed, 32 Oct 2015 07:28:00 GMT",
        "Wed, 21 Oct 2015 07:30:00 GMT, 1",
    ],
)
def test_invalid_retry_after_uses_exponential_backoff(chat, hint):
    run, calls, sleeps = chat

    run((429, hint), (429, hint), (200, None))

    assert len(calls) == 3
    assert sleeps == [8.0, 16.0]


def test_persistent_rate_limit_stops_at_five_attempts(chat, monkeypatch):
    monkeypatch.setattr("random.uniform", lambda low, high: high)
    run, calls, sleeps = chat

    with pytest.raises(requests.HTTPError) as error:
        run(*[(429, None)] * 4, (429, "121"), (200, None))

    assert error.value.response.status_code == 429
    assert len(calls) == 5
    assert sleeps == [12.0, 24.0, 48.0, 96.0]


def test_other_http_errors_are_raised_without_retry(chat):
    run, calls, sleeps = chat

    with pytest.raises(requests.HTTPError) as error:
        run((503, "20"), (200, None))

    assert error.value.response.status_code == 503
    assert len(calls) == 1
    assert sleeps == []


def test_obsolete_http_date_uses_rolling_century(chat, monkeypatch):
    now = datetime(2026, 12, 29, tzinfo=UTC).timestamp()
    monkeypatch.setattr("time.time", lambda: now)
    run, calls, sleeps = chat

    with pytest.raises(requests.HTTPError, match="Retry-After exceeds"):
        run((429, "Wednesday, 01-Jan-70 00:00:00 GMT"), (200, None))

    assert len(calls) == 1
    assert sleeps == []


def _section_handler(monkeypatch, reply):
    calls = []
    sleeps = []
    provider = OpenAICompatibleProvider("https://provider.invalid/v1")

    def post(url, *, json, **kwargs):
        section = json["response_format"]["json_schema"]["schema"]["title"]
        calls.append(section)
        status, body = reply(section, len(calls))
        response = requests.Response()
        response.status_code = status
        response.url = url
        response._content = body
        return response

    monkeypatch.setattr("requests.post", post)
    monkeypatch.setattr("time.sleep", sleeps.append)
    monkeypatch.setattr("pdf.initialize_llm_provider", lambda model: provider)
    return PDFHandler(), calls, sleeps


def _model_reply(payload):
    return json.dumps({"choices": [{"message": {"content": payload}}]}).encode()


def test_exhausted_transport_does_not_restart_the_section(monkeypatch):
    handler, calls, sleeps = _section_handler(monkeypatch, lambda *_: (429, b""))

    assert handler.extract_json_from_text("Synthetic resume") is None
    assert calls == ["BasicsSection"] * 5
    assert len(sleeps) == 4


@pytest.mark.parametrize(
    "malformed",
    [b"not an HTTP JSON body", _model_reply("not model JSON")],
    ids=["provider-envelope", "model-output"],
)
def test_malformed_fifth_response_still_allows_the_section_retry(monkeypatch, malformed):
    def reply(section, attempt):
        if attempt <= 4:
            return 429, b""
        if attempt == 5:
            return 200, malformed
        if section == "BasicsSection":
            return 200, _model_reply('{"basics":{"name":"Synthetic"}}')
        return 200, _model_reply("{}")

    handler, calls, sleeps = _section_handler(monkeypatch, reply)

    resume = handler.extract_json_from_text("Synthetic resume")
    assert resume.basics.name == "Synthetic"
    assert calls == ["BasicsSection"] * 6 + [
        "WorkSection",
        "EducationSection",
        "SkillsSection",
        "ProjectsSection",
        "AwardsSection",
    ]
    assert len(sleeps) == 4
