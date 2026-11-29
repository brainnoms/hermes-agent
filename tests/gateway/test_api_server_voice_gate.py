"""WF-B1c voice-gate unit tests: reflex-first routing branches, fail-open law, counters.

The reflex LLM and HA REST are stubbed at the module seam; the gate logic itself
(branching, round budget, allowlist, escalation-as-tool-call, metrics) runs for real.
"""
import asyncio
import json

import pytest

from gateway.platforms import api_server_voice_gate as vg


class _Adapter:
    """Stub big brain: ``_run_agent`` returns the shape the real lane returns."""

    def __init__(self, reply="The big brain says: partly cloudy tomorrow."):
        self.reply = reply
        self.calls = []

    async def _run_agent(self, **kwargs):
        self.calls.append(kwargs)
        return ({"final_response": self.reply}, {"prompt_tokens": 3, "completion_tokens": 4})


def _cfg(**over):
    cfg = vg.GateConfig()
    for k, v in over.items():
        setattr(cfg, k, v)
    cfg.metrics_path = ""  # no JSONL writes in unit tests
    return cfg


def _content(msg):
    return json.loads(msg.body.decode())["choices"][0]["message"]["content"]


def _llm_plain(text):
    async def _fake(cfg, messages, tools, on_content=None):
        return {"choices": [{"message": {"role": "assistant", "content": text}}]}
    return _fake


def _llm_seq(*msgs):
    it = iter(msgs)

    async def _fake(cfg, messages, tools, on_content=None):
        return {"choices": [{"message": next(it)}]}
    return _fake


def _tool_call(name, args, call_id="call_0"):
    return {"role": "assistant", "content": None,
            "tool_calls": [{"id": call_id, "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)}}]}


@pytest.fixture(autouse=True)
def _reset_stats():
    for key in vg._STATS:
        vg._STATS[key] = 0


@pytest.mark.asyncio
async def test_direct_answer_never_touches_big_brain(monkeypatch):
    monkeypatch.setattr(vg, "_reflex_llm", _llm_plain("It is 9:41 pm."))
    monkeypatch.setattr(vg, "truth_snapshot", _noop_snapshot())
    adapter = _Adapter()
    resp = await vg.handle_turn(adapter, _cfg(), run_kwargs={"user_message": "what time is it"},
                                user_message="what time is it", history=[], completion_id="c1",
                                model_name="hermes-reflex", created=1, session_id="s1",
                                gateway_session_key=None)
    assert "9:41" in _content(resp)
    assert adapter.calls == []  # the agent never ran
    assert vg._STATS["direct"] == 1 and vg._STATS["turns"] == 1


@pytest.mark.asyncio
async def test_execute_services_reads_back_without_big_brain(monkeypatch):
    async def _fake_llm(cfg, messages, tools, on_content=None):
        # first round asks for a service call; second round reads it back
        called = any(m.get("role") == "tool" for m in messages)
        if called:
            return {"choices": [{"message": {"role": "assistant", "content": "Entry light on."}}]}
        return {"choices": [{"message": _tool_call(
            "execute_services", {"domain": "light", "service": "turn_on",
                                 "service_data": {"entity_id": "light.front_entry"}})}]}
    monkeypatch.setattr(vg, "_reflex_llm", _fake_llm)
    monkeypatch.setattr(vg, "truth_snapshot", _noop_snapshot())
    executed = []

    async def _fake_call(cfg, domain, service, data):
        executed.append((domain, service, data["entity_id"]))
        return f"Called {domain}.{service} on {data['entity_id']}; result: {data['entity_id']}."
    monkeypatch.setattr(vg, "_ha_call_service", _fake_call)
    adapter = _Adapter()
    resp = await vg.handle_turn(adapter, _cfg(), run_kwargs={"user_message": "turn on the entry light"},
                                user_message="turn on the entry light", history=[], completion_id="c2",
                                model_name="hermes-reflex", created=1, session_id="s1",
                                gateway_session_key=None)
    assert "Entry light on." in _content(resp)
    assert executed == [("light", "turn_on", "light.front_entry")]
    assert adapter.calls == []
    assert vg._STATS["tool"] == 1 and vg._STATS["tool_calls_execute_services"] == 1


@pytest.mark.asyncio
async def test_escalate_is_a_countable_tool_call(monkeypatch):
    monkeypatch.setattr(vg, "_reflex_llm", _llm_seq(_tool_call(
        "escalate", {"stall": "Let me check the forecast.", "reason": "forecast"})))
    monkeypatch.setattr(vg, "truth_snapshot", _noop_snapshot())
    spoken = []

    def _fake_stall(cfg, text, target, voice):
        spoken.append(text)
    monkeypatch.setattr(vg, "_speak_stall", _fake_stall)
    adapter = _Adapter()
    resp = await vg.handle_turn(adapter, _cfg(stall_mode="side"),
                                run_kwargs={"user_message": "will it rain tomorrow",
                                            "requested_model": "hermes-reflex"},
                                user_message="will it rain tomorrow", history=[], completion_id="c3",
                                model_name="hermes-reflex", created=1, session_id="s1",
                                gateway_session_key=None)
    assert "big brain" in _content(resp)
    assert spoken == ["Let me check the forecast."]        # authored stall spoken, not canned
    assert len(adapter.calls) == 1
    # the marker model name must NOT reach the agent as a real model
    assert "requested_model" not in adapter.calls[0]
    assert vg._STATS["escalate"] == 1 and vg._STATS["tool_calls_escalate"] == 1


@pytest.mark.asyncio
async def test_out_of_envelope_domain_escalates(monkeypatch):
    monkeypatch.setattr(vg, "_reflex_llm", _llm_seq(_tool_call(
        "execute_services", {"domain": "homeassistant", "service": "restart", "service_data": {}})))
    monkeypatch.setattr(vg, "truth_snapshot", _noop_snapshot())
    monkeypatch.setattr(vg, "_speak_stall", lambda cfg, text, target, voice: None)
    adapter = _Adapter()
    resp = await vg.handle_turn(adapter, _cfg(), run_kwargs={"user_message": "restart the router"},
                                user_message="restart the router", history=[], completion_id="c4",
                                model_name="hermes-reflex", created=1, session_id="s1",
                                gateway_session_key=None)
    assert len(adapter.calls) == 1 and "big brain" in _content(resp)
    assert vg._STATS["escalate"] == 1


@pytest.mark.asyncio
async def test_reflex_failure_fails_open_to_big_brain(monkeypatch):
    async def _down(cfg, messages, tools, on_content=None):
        raise RuntimeError("cerebro down")
    monkeypatch.setattr(vg, "_reflex_llm", _down)
    monkeypatch.setattr(vg, "truth_snapshot", _noop_snapshot())
    monkeypatch.setattr(vg, "_speak_stall", lambda cfg, text, target, voice: None)
    adapter = _Adapter()
    resp = await vg.handle_turn(adapter, _cfg(), run_kwargs={"user_message": "hello"},
                                user_message="hello", history=[], completion_id="c5",
                                model_name="hermes-reflex", created=1, session_id="s1",
                                gateway_session_key=None)
    assert len(adapter.calls) == 1 and "big brain" in _content(resp)
    assert vg._STATS["failopen"] == 1 and vg._STATS["reflex_errors"] == 1


@pytest.mark.asyncio
async def test_marker_disabled_via_empty_env(monkeypatch):
    monkeypatch.setenv("API_SERVER_VOICE_GATE_MODEL", "")
    assert not vg.load_config().enabled()


@pytest.mark.asyncio
async def test_stats_routing_rate():
    vg._STATS.update({"turns": 10, "direct": 6, "tool": 1, "escalate": 2, "failopen": 1})
    rate = vg.stats_snapshot()["routing_rate"]
    assert rate["escalation_rate"] == pytest.approx(0.3)


def test_completion_to_sse_single_burst():
    # WF-B1c: HA extended_openai_conversation hardcodes stream=true — a marker
    # request that streams must still be served by the gate, as one legal SSE burst.
    import json as _json
    resp = vg.chat_response("c9", "hermes-reflex", 123, "It's raining later.",
                            usage={"prompt_tokens": 7, "completion_tokens": 4, "total_tokens": 11})
    sse = vg.completion_to_sse(resp)
    assert sse.content_type == "text/event-stream"
    assert sse.headers.get("X-Hermes-Voice-Gate") == "1"
    lines = [l for l in (sse.text or "").split("\n\n") if l.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    chunks = [_json.loads(l[len("data: "):]) for l in lines[:-1]]
    assert chunks[0]["object"] == "chat.completion.chunk"
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert chunks[1]["choices"][0]["delta"]["content"] == "It's raining later."
    assert chunks[1]["choices"][0]["finish_reason"] == "stop"
    assert chunks[2]["usage"]["total_tokens"] == 11


@pytest.mark.asyncio
async def test_direct_answer_carries_clock_date_envelope(monkeypatch):
    # WF-B1d H4/H5: the reflex system envelope must state the live local clock+date,
    # or `direct` time answers hallucinate ("10:00 AM" at 10:21).
    seen = {}

    async def _capture(cfg, messages, tools, on_content=None):
        seen["system"] = messages[0]["content"]
        return {"choices": [{"message": {"role": "assistant", "content": "It is 9:41 pm."}}]}
    monkeypatch.setattr(vg, "_reflex_llm", _capture)
    monkeypatch.setattr(vg, "truth_snapshot", _noop_snapshot())
    adapter = _Adapter()
    await vg.handle_turn(adapter, _cfg(), run_kwargs={"user_message": "what time is it"},
                         user_message="what time is it", history=[], completion_id="c7",
                         model_name="hermes-reflex", created=1, session_id="s1",
                         gateway_session_key=None)
    import datetime as _dt
    now = _dt.datetime.now()
    system = seen["system"]
    assert "Right now:" in system
    assert now.strftime("%A") in system and f"{now.day}," in system and str(now.year) in system


def test_envelope_clock_format_deterministic():
    from datetime import datetime as _dt
    ts = _dt(2026, 11, 18, 22, 5).timestamp()
    line = vg.envelope_clock(ts)
    assert line.startswith("Right now: Wednesday, November 18, 2026, 10:05 PM")


@pytest.mark.asyncio
async def test_direct_tool_marker_fails_open(monkeypatch):
    # WF-B1d F2: a `direct` reply wearing a [tool: ...] marker with ZERO tool calls
    # narrated an unearned success — fail open to the big brain, never ship the fiction.
    monkeypatch.setattr(vg, "_reflex_llm", _llm_plain(
        "Living room lights off [tool: execute_services → ok]"))
    monkeypatch.setattr(vg, "truth_snapshot", _noop_snapshot())
    monkeypatch.setattr(vg, "_speak_stall", lambda cfg, text, target, voice: None)
    adapter = _Adapter()
    resp = await vg.handle_turn(adapter, _cfg(),
                                run_kwargs={"user_message": "living room lights off"},
                                user_message="living room lights off", history=[],
                                completion_id="c8", model_name="hermes-reflex", created=1,
                                session_id="s1", gateway_session_key=None)
    assert "big brain" in _content(resp)          # the big brain answered, not the marker
    assert len(adapter.calls) == 1
    assert vg._STATS["direct"] == 0 and vg._STATS["failopen"] == 1


@pytest.mark.asyncio
async def test_tool_route_readback_keeps_marker_without_escalating(monkeypatch):
    # The marker is forbidden on `direct` only; a readback that DID call the service
    # stays on the tool route even if the marker leaks into its prose.
    async def _fake_llm(cfg, messages, tools, on_content=None):
        if any(m.get("role") == "tool" for m in messages):
            return {"choices": [{"message": {"role": "assistant",
                                             "content": "Entry light on [tool: execute_services → ok]."}}]}
        return {"choices": [{"message": _tool_call(
            "execute_services", {"domain": "light", "service": "turn_on",
                                 "service_data": {"entity_id": "light.front_entry"}})}]}
    monkeypatch.setattr(vg, "_reflex_llm", _fake_llm)
    monkeypatch.setattr(vg, "truth_snapshot", _noop_snapshot())
    async def _fake_call(cfg, domain, service, data):
        return f"Called {domain}.{service} on {data['entity_id']}."
    monkeypatch.setattr(vg, "_ha_call_service", _fake_call)
    adapter = _Adapter()
    resp = await vg.handle_turn(adapter, _cfg(),
                                run_kwargs={"user_message": "turn on the entry light"},
                                user_message="turn on the entry light", history=[],
                                completion_id="c10", model_name="hermes-reflex", created=1,
                                session_id="s1", gateway_session_key=None)
    assert "Entry light on" in _content(resp)
    assert adapter.calls == []
    assert vg._STATS["tool"] == 1 and vg._STATS["failopen"] == 0


def _noop_snapshot():
    async def _snap(cfg):
        return "- Test light: light.test (off)"
    return _snap


# -- WF-B1d H2/H3: truth-snapshot roster + freshness ------------------------------------------


def _reset_snapshot(monkeypatch):
    """Isolate the real snapshot cache per test: empty contents and an unbound lock
    (each pytest-asyncio test runs in its own event loop)."""
    monkeypatch.setitem(vg._SNAPSHOT_CACHE, "lock", asyncio.Lock())
    monkeypatch.setitem(vg._SNAPSHOT_CACHE, "text", "")
    monkeypatch.setitem(vg._SNAPSHOT_CACHE, "fetched_at", 0.0)


@pytest.mark.asyncio
async def test_roster_carries_switch_domain_not_just_lights(monkeypatch):
    # WF-B1d H2: the household's daily "living room floor lamp" is
    # switch.living_room_living_room_floor_lamp; a light-only roster hid a device
    # the reflex could command, and it stalled by asking (battery rows #1-#3).
    async def _states(ha_url, token, path, cfg):
        return [
            {"entity_id": "light.living_room_living_room", "state": "on",
             "attributes": {"friendly_name": "Living Room"}},
            {"entity_id": "switch.living_room_living_room_floor_lamp", "state": "off",
             "attributes": {"friendly_name": "Living Room Floor Lamp"}},
            {"entity_id": "sensor.water_heater_temp", "state": "54", "attributes": {}},
        ]
    monkeypatch.setattr(vg, "_ha_get", _states)
    _reset_snapshot(monkeypatch)
    snap = await vg.truth_snapshot(_cfg(ha_url="http://ha.test", ha_token="t"))
    assert "switch.living_room_living_room_floor_lamp" in snap
    assert "light.living_room_living_room" in snap
    assert "sensor.water_heater_temp" not in snap  # read-only domains stay out of the roster


@pytest.mark.asyncio
async def test_execute_services_kills_stale_roster_before_next_turn(monkeypatch):
    # WF-B1d H3: the 60 s cache let a follow-up turn act on the pre-command house —
    # "living room lights are already off" while they were on, once even narrating a
    # success with no call. After any execute_services (success OR failure) the gate
    # must not serve the snapshot it just changed.
    house = {"switch.living_room_living_room_floor_lamp": "off"}
    fetches = {"n": 0}

    async def _states(ha_url, token, path, cfg):
        fetches["n"] += 1
        return [{"entity_id": e, "state": s, "attributes": {"friendly_name": "Floor Lamp"}}
                for e, s in house.items()]

    async def _call(cfg, domain, service, data):
        house[data["entity_id"]] = "on" if service == "turn_on" else "off"
        return f"Called {domain}.{service} on {data['entity_id']}; result: {data['entity_id']}."

    async def _fake_llm(cfg, messages, tools, on_content=None):
        if any(m.get("role") == "tool" for m in messages):
            return {"choices": [{"message": {"role": "assistant", "content": "Floor lamp on."}}]}
        return {"choices": [{"message": _tool_call(
            "execute_services", {"domain": "switch", "service": "turn_on",
                                 "service_data": {"entity_id": "switch.living_room_living_room_floor_lamp"}})}]}

    monkeypatch.setattr(vg, "_reflex_llm", _fake_llm)
    monkeypatch.setattr(vg, "_ha_get", _states)
    monkeypatch.setattr(vg, "_ha_call_service", _call)
    _reset_snapshot(monkeypatch)
    cfg = _cfg(ha_url="http://ha.test", ha_token="t")
    resp = await vg.handle_turn(_Adapter(), cfg,
                                run_kwargs={"user_message": "turn on the living room floor lamp"},
                                user_message="turn on the living room floor lamp", history=[],
                                completion_id="c11", model_name="hermes-reflex", created=1,
                                session_id="s1", gateway_session_key=None)
    assert "Floor lamp on." in _content(resp)
    assert house["switch.living_room_living_room_floor_lamp"] == "on"
    assert vg._STATS["tool"] == 1 and vg._STATS["escalate"] == 0
    # The consecutive turn's roster must be refetched, not served the pre-command cache.
    n_after = fetches["n"]
    snap = await vg.truth_snapshot(cfg)
    assert fetches["n"] == n_after + 1
    assert "Floor Lamp: switch.living_room_living_room_floor_lamp (on)" in snap
