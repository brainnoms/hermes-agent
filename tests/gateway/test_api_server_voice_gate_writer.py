"""GATE-STREAM-WAKE (t_e53ba0f6): writer-wake tests for ``_write_sse_voice_gate``.

The voice-gate SSE writer forwards reflex deltas through an asyncio.Queue and must
emit the ``[DONE]`` tail the moment the gate's ``turn_task`` completes — not after
the full ``CHAT_COMPLETIONS_SSE_KEEPALIVE_SECONDS`` (10 s) idle timeout, which is
what compact single-unit answers (time/date) used to pay. ``handle_turn`` is stubbed
at the module seam (the writer imports it lazily per call); the response surface is
a byte-collecting fake, so the real writer loop runs unmodified.
"""
import asyncio
import json
import time

import pytest

from gateway.platforms import api_server as _api
from gateway.platforms import api_server_voice_gate as vg
from gateway.platforms.api_server_openai_routes import OpenAICompatRoutesMixin


class _FakeResponse:
    """Byte-collecting stand-in for ``web.StreamResponse`` (the writer only calls .write)."""

    def __init__(self):
        self.frames = bytearray()

    async def write(self, data):
        self.frames.extend(data)


class _WriterStub(OpenAICompatRoutesMixin):
    """The only ``self`` surface ``_write_sse_voice_gate`` touches is the SSE response."""

    def __init__(self):
        self.response = _FakeResponse()

    async def _prepare_sse_response(self, request, session_id, gateway_session_key):
        return self.response


def _content_chunks(stub):
    """Content delta strings (role chunk and sentinel echoes excluded) off the wire."""
    out = []
    for block in bytes(stub.response.frames).split(b"\n\n"):
        line = block.strip()
        if not line.startswith(b"data: ") or line == b"data: [DONE]":
            continue
        delta = json.loads(line[len(b"data: "):])["choices"][0]["delta"]
        if delta.get("content"):
            out.append(delta["content"])
    return out


def _fake_handle_turn(deltas=(), *, text="It is 9:41 pm.", delta_delay=0.05,
                      finish_delay=0.5, usage=None):
    """A ``handle_turn`` stand-in: emits deltas on the writer's queue, then completes.

    ``finish_delay`` keeps completion strictly after the last delta so the writer is
    parked in ``wait_for`` when the turn ends — the exact stall shape of the defect.
    """
    async def _fake(adapter, cfg, *, run_kwargs, user_message, history, completion_id,
                    model_name, created, session_id, gateway_session_key, source=None,
                    on_delta=None):
        for piece in deltas:
            await asyncio.sleep(delta_delay)
            if on_delta is not None:
                on_delta(piece)
        await asyncio.sleep(finish_delay)
        return vg.chat_response(completion_id, model_name, created, text,
                                usage=usage or {"prompt_tokens": 1, "completion_tokens": 1,
                                                "total_tokens": 2})
    return _fake


async def _run_writer(monkeypatch, handle_turn, *, keepalive=None, user_message="what time is it"):
    stub = _WriterStub()
    monkeypatch.setattr(vg, "handle_turn", handle_turn)
    if keepalive is not None:
        monkeypatch.setattr(_api, "CHAT_COMPLETIONS_SSE_KEEPALIVE_SECONDS", keepalive)
    t0 = time.monotonic()
    kwargs = dict(run_kwargs={"user_message": user_message}, user_message=user_message,
                  history=[], completion_id="cw-test", model_name="hermes-reflex",
                  created=1, session_id="s1")
    kwargs["gateway_session_key"] = None
    await stub._write_sse_voice_gate(None, vg.GateConfig(), **kwargs)
    return stub, time.monotonic() - t0


@pytest.mark.asyncio
async def test_turn_completion_wakes_writer_before_keepalive_timeout(monkeypatch):
    # The defect: with the real 10 s keepalive and no completion sentinel, the writer
    # sits in wait_for(queue.get(), 10.0) after the last delta — [DONE] lands ~10 s
    # after the gate finished (measured +10.04 s in production, t_24e11859). The
    # sentinel must collapse the tail to the turn's own completion time (~0.6 s here).
    stub, elapsed = await _run_writer(
        monkeypatch, _fake_handle_turn(["It is ", "9:41 pm."], finish_delay=0.5))
    assert elapsed < 5.0, f"writer slept {elapsed:.1f}s — keepalive stall not woken"
    raw = bytes(stub.response.frames)
    assert raw.endswith(b"data: [DONE]\n\n")
    assert _content_chunks(stub) == ["It is ", "9:41 pm."]
    tail = json.loads(raw.removesuffix(b"\n\n").split(b"\n\n")[-2][len(b"data: "):])
    assert tail["choices"][0]["finish_reason"] == "stop"
    assert tail["usage"]["total_tokens"] == 2
    assert b": keepalive" not in raw  # a fast turn must not pay a single idle tick


@pytest.mark.asyncio
async def test_long_turn_keeps_keepalives_and_still_ends_fast(monkeypatch):
    # Escalate path undisturbed: mid-turn keepalives still warm the socket (here at a
    # 0.2 s cadence), and at completion the sentinel must still collapse the tail.
    stub, elapsed = await _run_writer(
        monkeypatch,
        _fake_handle_turn(["Let me check the forecast. "],
                          text="Let me check the forecast. ",
                          delta_delay=0.05, finish_delay=0.7),
        keepalive=0.2, user_message="will it rain tomorrow")
    raw = bytes(stub.response.frames)
    assert raw.count(b": keepalive\n\n") >= 1, "mid-turn keepalives stopped firing"
    assert raw.endswith(b"data: [DONE]\n\n")
    assert "".join(_content_chunks(stub)) == "Let me check the forecast. "
    # ~0.75 s turn: the tail must not pay even one (shortened) keepalive on top.
    assert elapsed < 1.5, f"tail delayed {elapsed:.1f}s on a ~0.8 s turn"


@pytest.mark.asyncio
async def test_zero_delta_turn_still_ships_fallback_then_done(monkeypatch):
    # q2/q6 silent-by-design class (t_4d1b358e / t_bb55811f): a turn that flushes ZERO
    # deltas keeps its exact old shape — the held-back reply is written once as a final
    # chunk, then finish + [DONE]. The None sentinel must not echo as content or skip
    # the fallback, and must not re-introduce the 10 s plateau.
    stub, elapsed = await _run_writer(
        monkeypatch, _fake_handle_turn([], text="You're welcome.", finish_delay=0.0),
        user_message="thanks")
    assert elapsed < 5.0, f"zero-flush tail delayed {elapsed:.1f}s"
    assert _content_chunks(stub) == ["You're welcome."]
    raw = bytes(stub.response.frames)
    assert raw.endswith(b"data: [DONE]\n\n")
    tail = json.loads(raw.removesuffix(b"\n\n").split(b"\n\n")[-2][len(b"data: "):])
    assert tail["choices"][0]["finish_reason"] == "stop"


@pytest.mark.asyncio
async def test_zero_delta_zero_content_silent_shape_unchanged(monkeypatch):
    # The truly-silent shape: the gate spoke nothing. Wire stays role + finish + [DONE]
    # — no empty content chunk smuggled in by the sentinel path.
    stub, elapsed = await _run_writer(
        monkeypatch, _fake_handle_turn([], text="", finish_delay=0.0))
    assert elapsed < 5.0
    assert _content_chunks(stub) == []
    raw = bytes(stub.response.frames)
    assert raw.endswith(b"data: [DONE]\n\n")
    blocks = [b for b in raw.split(b"\n\n") if b.startswith(b"data: ")]
    chunks = [json.loads(b[len(b"data: "):]) for b in blocks[:-1]]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert all(not c["choices"][0]["delta"].get("content") for c in chunks[:-1])
