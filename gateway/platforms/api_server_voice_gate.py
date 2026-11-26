"""WF-B1c voice gate: reflex-first two-brain routing behind the OpenAI lane.

Design of record: wake-forge ``Design.md`` §5 (two-brain). A chat-completions request
whose ``model`` names the reflex marker (``API_SERVER_VOICE_GATE_MODEL``, default
``hermes-reflex``) runs the reflex-first lane; every other request is untouched.

Lane shape (one HTTP turn = one Home Assistant pipeline run = one voice, one chime):

1. REFLEX PASS — raw OpenAI call on the provider catalog (``API_SERVER_VOICE_GATE_PROVIDER``,
   default ``cerebro``) with a small system envelope (persona + laws + a code-injected truth
   snapshot: live light + switch roster + current weather) and two tools: ``execute_services``
   (HA-shaped hands) and ``escalate(stall, reason)``.
2. BRANCHES:
   - plain content            -> returned directly (``direct``). The agent never runs.
   - execute_services         -> executed against HA REST (domain allowlist); any call
                                 invalidates the roster cache so the next turn reads
                                 post-command state (WF-B1d H3), result read back to the
                                 reflex for a spoken readback (``tool``).
   - escalate(stall, reason)  -> the authored stall is spoken through HA ``tts.speak``
                                 (side channel, same TTS entity as the pipeline answer) and
                                 the BIG BRAIN (stock ``_run_agent``) answers (``escalate``).
3. METRICS — one JSONL line per turn at ``API_SERVER_VOICE_GATE_METRICS`` plus in-process
   counters exposed at ``GET /v1/voice_gate/stats``. Escalation *is* a tool call, so the
   routing rate is a metric, not folklore (§5).

Fail-open law: an unreachable reflex, a malformed reply, or an out-of-envelope tool call
escalates (the big brain is the fallback, never silence). A failed big-brain run keeps the
502 semantics of the ordinary lane.

STALL-LOCAL (t_1c0ddbca): the side-channel stall obeys household law — it plays on the
device whose mic heard the input, in the voice of the agent the wake word addressed.
Source context arrives with the turn two ways: the HA-side fork stamps ``hermes_ha
= {"device_id": ...}`` into the request body (satellite device, every satellite), and
the crown's VACA satellite injects ``[ha-src satellite=... agent=...]`` into the system
prompt via ``conversation_extra_system_prompt`` (the agent identity lives in the
pipeline choice, which only the satellite layer knows). Resolution order for the stall
target: satellite marker map -> device-id map -> env default (env never overrides a
known source). Voice: marker agent -> voice map -> omit (shim default = device agent's
default voice). Long escalations keep the floor: the filler re-stalls on a refresh
interval while the big brain is pending, drawn from progressive registers
(initial ack -> progress -> apologetic-long) and never the same text twice in a row.

Env (all read per request; no restart needed to retune):
  API_SERVER_VOICE_GATE_MODEL            marker model name ("" disables the gate)
  API_SERVER_VOICE_GATE_PROVIDER         provider-catalog name for the reflex LLM
  API_SERVER_VOICE_GATE_LLM              reflex model id
  API_SERVER_VOICE_GATE_TIMEOUT          reflex HTTP timeout seconds (default 7.0)
  API_SERVER_VOICE_GATE_HA_URL / _TOKEN  HA REST base + bearer (default HASS_URL/HASS_TOKEN)
  API_SERVER_VOICE_GATE_STALL_MODE       side | inline | off   (default side)
  API_SERVER_VOICE_GATE_STALL_ENTITY     tts entity for the stall (required for side)
  API_SERVER_VOICE_GATE_STALL_TARGET     fallback media_player (used only when no source)
  API_SERVER_VOICE_GATE_STALL_SATELLITES "satellite_entity:media_player[,...]" marker map
  API_SERVER_VOICE_GATE_STALL_DEVICES    "ha_device_id:media_player[,...]" fallback map
  API_SERVER_VOICE_GATE_STALL_AGENT_VOICES "agent:voice[,...]" (marker agent -> tts voice)
  API_SERVER_VOICE_GATE_STALL_REFRESH_SECONDS   re-stall interval while big brain pending
                                                (default 10.0; 0 disables refresh)
  API_SERVER_VOICE_GATE_STALL_REFRESH_REPEATS   max refresh stalls (default 2)
  API_SERVER_VOICE_GATE_STALL_POOL_INITIAL / _PROGRESS / _LONG
                                         "|"-separated phrase pools per register
  API_SERVER_VOICE_GATE_ALLOWED_DOMAINS  execute_services domain allowlist
  API_SERVER_VOICE_GATE_METRICS          JSONL path (~ expanded; empty disables the file)
  API_SERVER_VOICE_GATE_STREAM           reflex token-streaming ("0" restores the
                                         single-burst completion_to_sse dialect)

GATE-STREAM (t_4d1b358e): the reflex pass runs against the provider with ``stream: true``
and its content deltas ride straight through the gate onto the SSE wire — the first
sentence reaches HA's TTS stage at *sentence end*, not generation end. Guard rails:
a leading ``[`` (the F2 tool-marker risk) holds the turn back to the buffered burst so a
fail-open never speaks a marker fragment; escalation keeps the stall queue semantics (the
big-brain answer is one end-of-turn chunk that queues behind the side-channel stall);
ledger counters are untouched; the shim's flush cadence + pacing floor live downstream
and are unchanged. The turn ledger gains ``first_delta_ms`` (t0 -> first forwarded
delta) and per-round ``reflex_ttft_rounds`` for waterfall attribution.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import os
import re
import ssl
import time
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)

_MARKER_DEFAULT = "hermes-reflex"
# WF-B1d H3: 60 s of cache let back-to-back commands act on stale house state ("already
# off" while they were on). 5 s sits above the cost of one /api/states per conversational
# burst and stays near the 1–3 s Hue group-state lag; execute_services additionally
# invalidates the cache outright (invalidate_snapshot), so the gate never acts on a house
# it itself just changed.
_SNAPSHOT_TTL = 5.0
_REFLEX_MAX_ROUNDS = 2
_REFLEX_HISTORY_TAIL = 6
_REFLEX_HISTORY_CAP = 400
_DEFAULT_STALL = "Let me check that for you."

# STALL-LOCAL phrase registers (owner feel-spec 2026-11-25): first filler acknowledges,
# refreshes report progress, later refreshes apologize for the wait — different registers,
# never the same text two stalls in a row (see _next_stall).
_STALL_POOLS_DEFAULT = {
    "initial": ["Let me check that for you.", "One moment — looking into it.",
                "Give me a second on that.", "On it, checking now."],
    "progress": ["Still checking.", "Just a moment longer.", "Working on it."],
    "long": ["Sorry this is taking a bit longer than expected.",
             "Still on it — thanks for your patience.",
             "This one is taking a while, but I have not lost it."],
}
_STALL_ROT: dict[str, int] = {"initial": 0, "progress": 0, "long": 0}
_STALL_LAST: str = ""

# Household defaults for the source maps; env vars below override wholesale.
_STALL_SATELLITES_DEFAULT = {
    "assist_satellite.vaca_crown": "media_player.vaca_crown_media_player",
    "assist_satellite.living_room_dot_assist_satellite": "media_player.living_room_dot_speaker",
}
_STALL_DEVICES_DEFAULT = {
    # Device registry ids: "VACA crown" and "Echo Dot 9C2037" (assist_satellite and
    # media_player share a device on both satellites).
    "f3a65d87042c088021c3b5a0d272a767": "media_player.vaca_crown_media_player",
    "0f5968d15fa2e0bbb9b730234f6a6cf6": "media_player.living_room_dot_speaker",
}
_STALL_AGENT_VOICES_DEFAULT = {"donna": "donna", "orbit": "jarvis"}

# [ha-src satellite=... agent=...] — injected per run by the crown satellite (VACA)
# through conversation_extra_system_prompt; rendered into the system turn by the fork.
_HA_SRC_RE = re.compile(r"\[\s*ha-src\b([^\]]*)\]", re.IGNORECASE)

_STATS: dict[str, int] = {
    "turns": 0, "direct": 0, "tool": 0, "escalate": 0, "failopen": 0,
    "tool_calls_execute_services": 0, "tool_calls_escalate": 0,
    "reflex_errors": 0, "stalls_spoken": 0, "stall_errors": 0,
}
_SNAPSHOT_CACHE: dict[str, Any] = {"text": "", "fetched_at": 0.0, "lock": asyncio.Lock()}
_STALL_TASKS: set = set()


@dataclass
class GateConfig:
    marker: str = _MARKER_DEFAULT
    provider: str = "cerebro"
    llm: str = "Qwen3.8-Flash-Next-UD-Q4_K_XL-PLE8-v2"
    timeout: float = 7.0
    ha_url: str = ""
    ha_token: str = ""
    stall_mode: str = "side"
    stall_entity: str = ""
    stall_target: str = ""
    stall_satellites: dict = field(default_factory=lambda: dict(_STALL_SATELLITES_DEFAULT))
    stall_devices: dict = field(default_factory=lambda: dict(_STALL_DEVICES_DEFAULT))
    stall_agent_voices: dict = field(default_factory=lambda: dict(_STALL_AGENT_VOICES_DEFAULT))
    stall_refresh_seconds: float = 10.0
    stall_refresh_repeats: int = 2
    stall_pools: dict = field(default_factory=lambda: {k: list(v) for k, v in _STALL_POOLS_DEFAULT.items()})
    allowed_domains: frozenset = field(default_factory=lambda: frozenset(
        {"light", "switch", "scene", "media_player", "lock", "cover", "fan", "vacuum", "climate"}))
    metrics_path: str = ""
    # GATE-STREAM (t_4d1b358e): stream reflex deltas through the gate's SSE lane.
    # Set API_SERVER_VOICE_GATE_STREAM=0 to restore the buffered completion_to_sse.
    stream: bool = True

    def enabled(self) -> bool:
        return bool(self.marker)


def _env_map(name: str, default: dict) -> dict:
    """Parse a ``a:b,c:d`` env map; unset env keeps household defaults."""
    raw = os.environ.get(name)
    if raw is None:
        return dict(default)
    out = {}
    for pair in raw.split(","):
        key, sep, val = pair.partition(":")
        if sep and key.strip() and val.strip():
            out[key.strip()] = val.strip()
    return out


def _env_pool(name: str, default: list) -> list:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return list(default)
    return [p.strip() for p in raw.split("|") if p.strip()]


def load_config() -> GateConfig:
    domains = os.environ.get("API_SERVER_VOICE_GATE_ALLOWED_DOMAINS", "")
    allowed = frozenset(d.strip() for d in domains.split(",") if d.strip()) or GateConfig().allowed_domains
    try:
        timeout = float(os.environ.get("API_SERVER_VOICE_GATE_TIMEOUT", "7.0"))
    except ValueError:
        timeout = 7.0
    try:
        refresh_seconds = float(os.environ.get("API_SERVER_VOICE_GATE_STALL_REFRESH_SECONDS", "10.0"))
    except ValueError:
        refresh_seconds = 10.0
    try:
        refresh_repeats = int(os.environ.get("API_SERVER_VOICE_GATE_STALL_REFRESH_REPEATS", "2"))
    except ValueError:
        refresh_repeats = 2
    return GateConfig(
        marker=os.environ.get("API_SERVER_VOICE_GATE_MODEL", _MARKER_DEFAULT).strip(),
        provider=os.environ.get("API_SERVER_VOICE_GATE_PROVIDER", "cerebro").strip() or "cerebro",
        llm=os.environ.get("API_SERVER_VOICE_GATE_LLM", "Qwen3.8-Flash-Next-UD-Q4_K_XL-PLE8-v2").strip(),
        timeout=timeout,
        ha_url=os.environ.get("API_SERVER_VOICE_GATE_HA_URL") or os.environ.get("HASS_URL", ""),
        ha_token=os.environ.get("API_SERVER_VOICE_GATE_TOKEN") or os.environ.get("HASS_TOKEN", ""),
        stall_mode=(os.environ.get("API_SERVER_VOICE_GATE_STALL_MODE", "side").strip().lower() or "side"),
        stall_entity=os.environ.get("API_SERVER_VOICE_GATE_STALL_ENTITY", "").strip(),
        stall_target=os.environ.get("API_SERVER_VOICE_GATE_STALL_TARGET", "").strip(),
        stall_satellites=_env_map("API_SERVER_VOICE_GATE_STALL_SATELLITES", _STALL_SATELLITES_DEFAULT),
        stall_devices=_env_map("API_SERVER_VOICE_GATE_STALL_DEVICES", _STALL_DEVICES_DEFAULT),
        stall_agent_voices=_env_map("API_SERVER_VOICE_GATE_STALL_AGENT_VOICES", _STALL_AGENT_VOICES_DEFAULT),
        stall_refresh_seconds=max(0.0, refresh_seconds),
        stall_refresh_repeats=max(0, refresh_repeats),
        stall_pools={
            "initial": _env_pool("API_SERVER_VOICE_GATE_STALL_POOL_INITIAL", _STALL_POOLS_DEFAULT["initial"]),
            "progress": _env_pool("API_SERVER_VOICE_GATE_STALL_POOL_PROGRESS", _STALL_POOLS_DEFAULT["progress"]),
            "long": _env_pool("API_SERVER_VOICE_GATE_STALL_POOL_LONG", _STALL_POOLS_DEFAULT["long"]),
        },
        allowed_domains=allowed,
        metrics_path=os.environ.get(
            "API_SERVER_VOICE_GATE_METRICS", "~/.hermes/logs/voice_gate.jsonl").strip(),
        stream=os.environ.get("API_SERVER_VOICE_GATE_STREAM", "1").strip().lower()
        not in ("0", "false", "no", "off"),
    )


# -- OpenAI-completion response builder ------------------------------------------------------

def chat_response(completion_id: str, model_name: str, created: int, content: str,
                  *, usage: Optional[dict] = None, headers: Optional[dict] = None):
    from aiohttp import web
    payload = {
        "id": completion_id, "object": "chat.completion", "created": created, "model": model_name,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": int((usage or {}).get("prompt_tokens") or 0),
                  "completion_tokens": int((usage or {}).get("completion_tokens") or 0),
                  "total_tokens": int((usage or {}).get("total_tokens") or 0)},
    }
    return web.json_response(payload, headers=headers or {"X-Hermes-Voice-Gate": "1"})


def completion_to_sse(response):
    """Wrap a finished chat-completion web.Response as a single-chunk SSE body.

    WF-B1c: HA's extended_openai_conversation hardcodes ``stream: true``, so a
    voice lane that only answered non-stream requests would send every real turn
    back around the gate. The whole completion is known at return time (the stall
    was already spoken mid-turn), so one legal SSE burst — role delta, content
    delta, finish chunk, usage chunk, ``[DONE]`` — is all a stream-parsing client
    needs. Buffered body, no incremental tokens.
    """
    import json as _json
    from aiohttp import web
    payload = _json.loads(response.text)
    base = {"id": payload["id"], "object": "chat.completion.chunk",
            "created": payload["created"], "model": payload["model"]}
    chunk_role = dict(base, choices=[{"index": 0,
                                      "delta": {"role": "assistant", "content": ""},
                                      "finish_reason": None}])
    chunk_text = dict(base, choices=[{
        "index": 0,
        "delta": {"content": payload["choices"][0]["message"]["content"]},
        "finish_reason": "stop"}])
    chunk_usage = dict(base, choices=[], usage=payload.get("usage") or {})
    body = "".join("data: " + _json.dumps(c) + "\n\n"
                   for c in (chunk_role, chunk_text, chunk_usage)) + "data: [DONE]\n\n"
    headers = {k: v for k, v in response.headers.items() if k.lower() != "content-type"}
    return web.Response(text=body, content_type="text/event-stream", headers=headers)


# -- Truth snapshot (code ground truth, orbit law: the model never invents entities) ----------

# F2 honesty guard: a spoken answer must never carry a literal tool-call marker
# ("[tool: execute_services → ok]") — the marker is plumbing, and a `direct` reply
# wearing one narrated a success it never earned.
_TOOL_MARKER_RE = re.compile(r"\[\s*tool\b", re.IGNORECASE)


def envelope_clock(now: Optional[float] = None) -> str:
    """One-line current local wall-clock/date for the truth envelope (H4/H5). Computed
    per-turn, never cached with the 60 s snapshot: `what time is it` must quote the live
    minute, not a stale snapshot."""
    dt = datetime.datetime.fromtimestamp(time.time() if now is None else now)
    meridiem = "AM" if dt.hour < 12 else "PM"
    hour12 = dt.hour % 12 or 12
    tz = dt.tzname()
    return (f"Right now: {dt:%A}, {dt:%B} {dt.day}, {dt.year}, {hour12}:{dt.minute:02d} {meridiem}"
            + (f" {tz}" if tz else ""))


async def _ha_get(ha_url: str, token: str, path: str, cfg: GateConfig):
    import aiohttp
    async with aiohttp.ClientSession() as session:
        async with session.get(ha_url.rstrip("/") + path,
                               headers={"Authorization": f"Bearer {token}"},
                               timeout=aiohttp.ClientTimeout(total=5.0),
                               ssl=False) as resp:
            resp.raise_for_status()
            return await resp.json()


async def truth_snapshot(cfg: GateConfig) -> str:
    """Light + switch roster + weather.now, cached ~5 s and invalidated on every
    execute_services (see invalidate_snapshot). Empty string on failure (reflex escalates
    entity questions instead when the roster is missing — honest, not apocryphal)."""
    if not cfg.ha_url or not cfg.ha_token:
        return ""
    now = time.monotonic()
    async with _SNAPSHOT_CACHE["lock"]:
        if now - float(_SNAPSHOT_CACHE["fetched_at"]) < _SNAPSHOT_TTL and _SNAPSHOT_CACHE["text"]:
            return str(_SNAPSHOT_CACHE["text"])
        try:
            states = await _ha_get(cfg.ha_url, cfg.ha_token, "/api/states", cfg)
            lines = []
            for ent in states:
                eid = ent.get("entity_id", "")
                # WF-B1d H2: switch.* is commandable household truth too — the family's
                # daily "living room floor lamp" is switch.living_room_living_room_floor_lamp,
                # and a light-only roster made the reflex stall by asking. Friendly names
                # lie about rooms; the entity_id in every line is the tie-breaker.
                if eid.startswith("light.") or eid.startswith("switch."):
                    name = (ent.get("attributes") or {}).get("friendly_name") or eid
                    lines.append(f"- {name}: {eid} ({ent.get('state')})")
                elif eid == "weather.home":
                    attrs = ent.get("attributes") or {}
                    temp = attrs.get("temperature")
                    lines.append(f"- weather.home now: {ent.get('state')}, {temp}°F "
                                 "(for *right now*; any forecast must escalate)")
            text = "\n".join(lines)
            _SNAPSHOT_CACHE["text"] = text
            _SNAPSHOT_CACHE["fetched_at"] = now
            return text
        except Exception as exc:
            logger.warning("[voice-gate] truth snapshot failed: %s", exc)
            return str(_SNAPSHOT_CACHE["text"] or "")


def invalidate_snapshot() -> None:
    """WF-B1d H3: any house change made through the gate ages the truth cache to zero —
    lazily refetched under its own lock on the next turn. No lock needed here: a plain
    float store is atomic on the event loop, and racing a fetch just refreshes twice."""
    _SNAPSHOT_CACHE["fetched_at"] = 0.0


# -- Reflex LLM pass --------------------------------------------------------------------------

_REFLEX_SYSTEM = """You are Reflex, the instant voice of the Minowicz household. Your answers are SPOKEN: \
one or two short plain sentences, no lists, no markdown, no invented facts.
Rules:
- The "Right now:" line below is the current local time and date, true at this turn. Answer \
time/date questions from it directly, no tool; never invent a different one.
- Your answer is SPOKEN words only: never write tool-call markers or logs in it \
(e.g. nothing like "[tool: execute_services → ok]").
- The house device list below is the ONLY truth about entities. For a home command on a listed \
device (turn on/off, set scene, etc.), call execute_services with an exact entity_id from the list. \
Never guess an entity_id that is not listed.
- After a service result comes back, read it back in one short spoken sentence (e.g. "Entry light on.").
- Right-now temperature for the house is in the weather line below. Forecasts or anything beyond \
the list below: call escalate.
- Anything you are not sure about, any question needing tools you do not have, anything conversational \
beyond small talk (memory, timers, complex planning, multi-step): call escalate with `stall` — a short \
spoken line you author yourself (max 8 words, matches the request, e.g. "Let me check that for you.") \
and `reason` — a terse internal note.
- Small talk ("thanks", "who are you") you answer yourself; escalate only real work.
- Call at most one tool per round. Tool-hunger is a failure: if nothing fits, answer or escalate."""

_EXECUTE_TOOL = {
    "type": "function",
    "function": {
        "name": "execute_services",
        "description": "Call one Home Assistant service on a device from the house device list.",
        "parameters": {
            "type": "object",
            "properties": {
                "domain": {"type": "string", "description": "Service domain, e.g. light, switch, scene"},
                "service": {"type": "string", "description": "Service name, e.g. turn_on, turn_off, toggle"},
                "service_data": {"type": "object",
                                 "description": "Service payload; MUST include entity_id from the device list"},
            },
            "required": ["domain", "service", "service_data"],
        },
    },
}

_ESCALATE_TOOL = {
    "type": "function",
    "function": {
        "name": "escalate",
        "description": "Hand this turn to the big brain (slower, smarter, wider tools).",
        "parameters": {
            "type": "object",
            "properties": {
                "stall": {"type": "string", "description": "Short spoken line (max 8 words) played while checking"},
                "reason": {"type": "string", "description": "Terse internal note for the routing log"},
            },
            "required": ["stall"],
        },
    },
}


class _StreamAssembler:
    """Fold incremental chat-completion SSE chunks into the non-streaming response shape.

    GATE-STREAM: content deltas also fire ``on_content(piece)`` the moment they arrive
    (the gate's SSE writer owns the forwarding policy; this class only assembles).
    Tool-call deltas accumulate per ``index`` (arguments arrive token-sliced). The
    usage chunk (``stream_options.include_usage``) has empty ``choices`` and lands last.
    ``result()["choices"]`` is non-empty by contract only when at least one chunk
    carried a choice — an aborted stream therefore fails ``_first_choice`` the same way
    a malformed completion did (fail-open to the big brain).
    """

    def __init__(self, on_content=None):
        self._on_content = on_content
        self._started = time.monotonic()
        self.parts: list[str] = []
        self.tools: dict[int, dict] = {}
        self.usage: Optional[dict] = None
        self.finish: Optional[str] = None
        self.ttft_ms = 0
        self.saw_choice = False

    def feed(self, d: dict) -> None:
        if d.get("usage"):
            self.usage = d["usage"]
        for choice in d.get("choices") or []:
            self.saw_choice = True
            if choice.get("finish_reason"):
                self.finish = choice["finish_reason"]
            delta = choice.get("delta") or {}
            piece = delta.get("content")
            if piece:
                if not self.ttft_ms:
                    self.ttft_ms = int((time.monotonic() - self._started) * 1000)
                self.parts.append(piece)
                if self._on_content is not None:
                    self._on_content(piece)
            for tcd in delta.get("tool_calls") or []:
                slot = self.tools.setdefault(
                    int(tcd.get("index") or 0),
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if tcd.get("id"):
                    slot["id"] = tcd["id"]
                fn = tcd.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]

    def result(self) -> dict:
        message: dict = {"role": "assistant", "content": "".join(self.parts)}
        if self.tools:
            message["tool_calls"] = [self.tools[i] for i in sorted(self.tools)]
        choices = [{"index": 0, "message": message,
                    "finish_reason": self.finish or "stop"}] if self.saw_choice else []
        return {"choices": choices, "usage": self.usage or {}, "_ttft_ms": self.ttft_ms}


async def _reflex_llm(cfg: GateConfig, messages: list[dict], tools: list[dict],
                      on_content=None) -> dict:
    """One raw OpenAI chat-completions call on the provider catalog. Raises on any failure.

    ``on_content`` (GATE-STREAM) switches the call to ``stream: true`` and folds deltas
    through :class:`_StreamAssembler`; the returned dict carries the same shape the
    buffered call returned (``choices``/``usage``) plus ``_ttft_ms`` for attribution.
    ``stream_options.include_usage`` is requested so the ledger keeps its usage numbers;
    a server that rejects the field gets one retry without it.
    """
    import aiohttp
    from hermes_cli.runtime_provider import resolve_runtime_provider
    runtime = resolve_runtime_provider(requested=cfg.provider, target_model=cfg.llm)
    base = (runtime.get("base_url") or "").rstrip("/")
    key = runtime.get("api_key") or ""
    if not base or not key:
        raise RuntimeError(f"voice-gate: provider {cfg.provider!r} unresolved (base_url/api_key empty)")
    body = {
        "model": cfg.llm,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0,
        "max_tokens": 200,
        "stream": bool(on_content),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if on_content:
        body["stream_options"] = {"include_usage": True}
    headers = {"Authorization": f"Bearer {key}"}
    timeout = aiohttp.ClientTimeout(total=cfg.timeout)

    async def _consume_stream(resp) -> dict:
        # GATE-STREAM: oMLX does not close an include_usage stream until ~10 s after the
        # final token (usage never arrives). finish_reason marks the content complete —
        # give a late usage chunk a 250 ms grace, then close. Deltas already streamed
        # through on_content; this only governs when the gate may emit its own tail.
        asm = _StreamAssembler(on_content)
        ait = resp.content.__aiter__()
        while True:
            try:
                raw = await asyncio.wait_for(ait.__anext__(),
                                             timeout=0.25 if asm.finish else None)
            except (asyncio.TimeoutError, StopAsyncIteration):
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue  # SSE comments, keepalives, blank separators
            payload = line[len("data:"):].strip()
            if payload == "[DONE]":
                break
            try:
                asm.feed(json.loads(payload))
            except Exception:
                continue
        return asm.result()

    async with aiohttp.ClientSession() as session:
        if not on_content:
            async with session.post(base + "/chat/completions", json=body,
                                    headers=headers, timeout=timeout) as resp:
                if resp.status != 200:
                    text = (await resp.text())[:300]
                    raise RuntimeError(f"reflex LLM HTTP {resp.status}: {text}")
                return await resp.json()
        async with session.post(base + "/chat/completions", json=body,
                                headers=headers, timeout=timeout) as resp:
            if resp.status == 400:
                # Older servers 400 on unknown stream_options; retry once without it
                # rather than lose the turn to a dialect mismatch.
                text400 = (await resp.text())[:200]
                logger.warning("[voice-gate] stream call 400 (%s) — retrying without stream_options",
                               text400[:120])
                body.pop("stream_options", None)
            else:
                if resp.status != 200:
                    text = (await resp.text())[:300]
                    raise RuntimeError(f"reflex LLM HTTP {resp.status}: {text}")
                return await _consume_stream(resp)
        async with session.post(base + "/chat/completions", json=body,
                                headers=headers, timeout=timeout) as resp:
            if resp.status != 200:
                text = (await resp.text())[:300]
                raise RuntimeError(f"reflex LLM HTTP {resp.status}: {text}")
            return await _consume_stream(resp)


def _first_choice(data: dict) -> dict:
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("reflex LLM returned no choices")
    return choices[0].get("message") or {}


def _history_tail(history: list[dict], user_message: str) -> list[dict]:
    tail = []
    for msg in history[-_REFLEX_HISTORY_TAIL:]:
        role = msg.get("role")
        content = msg.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str) or not content.strip():
            continue
        tail.append({"role": role, "content": content[:_REFLEX_HISTORY_CAP]})
    return tail


# -- HA service execution ---------------------------------------------------------------------

async def _ha_call_service(cfg: GateConfig, domain: str, service: str, data: dict) -> str:
    """POST one service call; returns a terse factual readback string. Raises on failure."""
    import aiohttp
    url = f"{cfg.ha_url.rstrip('/')}/api/services/{domain}/{service}"
    async with aiohttp.ClientSession() as session:
        async with session.post(url, json=data,
                                headers={"Authorization": f"Bearer {cfg.ha_token}"},
                                timeout=aiohttp.ClientTimeout(total=6.0),
                                ssl=False) as resp:
            body = await resp.text()
            if resp.status not in (200, 201):
                raise RuntimeError(f"HA {domain}.{service} -> HTTP {resp.status}: {body[:200]}")
            try:
                changed = [e.get("entity_id") for e in json.loads(body)] if body else []
            except Exception:
                changed = []
    changed_txt = ", ".join(changed[:4]) if changed else "no entity changed"
    return f"Called {domain}.{service} on {data.get('entity_id', data)}; result: {changed_txt}."


# -- Stall side channel -----------------------------------------------------------------------

def _parse_ha_src(prompt: str) -> dict:
    """Pull the ``[ha-src satellite=... agent=...]`` marker out of the system prompt."""
    m = _HA_SRC_RE.search(prompt or "")
    if not m:
        return {}
    out: dict[str, str] = {}
    for tok in m.group(1).split():
        key, sep, val = tok.partition("=")
        if sep and key.strip() and val.strip():
            out[key.strip().lower()] = val.strip()
    return out


def strip_ha_src(prompt: str) -> str:
    """Remove the marker so it never reaches a brain's persona or history."""
    return _HA_SRC_RE.sub("", prompt or "").strip()


def _stall_source(cfg: GateConfig, ha_src: dict, marker: dict) -> tuple[str, str, str]:
    """Resolve (target, voice, how) for this turn's stall.

    Target law: a known source always wins; the env target is the fallback, never an
    override. Voice law: the addressed agent's voice; omitted = the device agent's
    default voice (what the pipeline answer itself uses).
    """
    sat = marker.get("satellite", "")
    target = cfg.stall_satellites.get(sat, "")
    how = f"satellite:{sat}" if target else ""
    dev = str(ha_src.get("device_id") or "")
    if not target and dev:
        target = cfg.stall_devices.get(dev, "")
        how = f"device:{dev}" if target else ""
    if not target:
        target, how = cfg.stall_target, "env-default"
    voice = cfg.stall_agent_voices.get(marker.get("agent", "\x00none\x00"), "")
    return target, voice, how


def _next_stall(cfg: GateConfig, register: str, authored: str = "") -> str:
    """Pick the next stall line from a register, never repeating the previous stall.

    The initial register prefers the reflex's authored line (it matches the request)
    unless that is exactly what was last spoken — variety is the owner's feel-spec.
    """
    global _STALL_LAST
    pool = cfg.stall_pools.get(register) or _STALL_POOLS_DEFAULT[register]
    text = ""
    if register == "initial" and authored and authored.strip() != _STALL_LAST:
        text = authored.strip()
    else:
        for _ in range(len(pool)):
            cand = pool[_STALL_ROT.get(register, 0) % len(pool)]
            _STALL_ROT[register] = _STALL_ROT.get(register, 0) + 1
            if cand != _STALL_LAST or len(pool) == 1:
                text = cand
                break
        text = text or pool[0]
    _STALL_LAST = text
    return text


def _speak_stall(cfg: GateConfig, text: str, target: str, voice: str) -> None:
    """Fire-and-forget tts.speak on the resolved target (same TTS entity as the answer).

    ``voice`` rides the wyoming SynthesizeVoice field — HA passes it through to the
    shim, which honors it verbatim (clone names route Base+ref_audio, presets route
    CustomVoice). Returns once scheduled; errors land in stats + log, never in the turn.
    """
    if cfg.stall_mode != "side" or not cfg.stall_entity or not target:
        return
    async def _run():
        import aiohttp
        payload = {"entity_id": cfg.stall_entity,
                   "media_player_entity_id": target,
                   "message": text}
        if voice:
            # wyoming declares ATTR_VOICE in supported_options — the tts.speak REST
            # schema rejects a top-level voice field with 400; options{} is the seam.
            payload["options"] = {"voice": voice}
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                        cfg.ha_url.rstrip("/") + "/api/services/tts/speak",
                        json=payload,
                        headers={"Authorization": f"Bearer {cfg.ha_token}"},
                        timeout=aiohttp.ClientTimeout(total=5.0),
                        ssl=False) as resp:
                    if resp.status not in (200, 201):
                        _STATS["stall_errors"] += 1
                        logger.warning("[voice-gate] stall HTTP %s", resp.status)
                    else:
                        _STATS["stalls_spoken"] += 1
        except Exception as exc:
            _STATS["stall_errors"] += 1
            logger.warning("[voice-gate] stall failed: %s", exc)
    task = asyncio.create_task(_run())
    _STALL_TASKS.add(task)
    task.add_done_callback(_STALL_TASKS.discard)


def _start_stall_refresher(cfg: GateConfig, target: str, voice: str) -> asyncio.Task:
    """Keep the floor while the big brain works: re-stall on an interval, progressing
    through the registers (progress -> apologetic-long). Cancel when the turn finishes."""
    async def _loop():
        try:
            for i in range(1, cfg.stall_refresh_repeats + 1):
                await asyncio.sleep(cfg.stall_refresh_seconds)
                _speak_stall(cfg, _next_stall(cfg, "progress" if i == 1 else "long"),
                             target, voice)
        except asyncio.CancelledError:
            pass
    return asyncio.create_task(_loop())


# -- Metrics ------------------------------------------------------------------------------------

def _record(turn: dict) -> None:
    _STATS["turns"] += 1
    for key in ("direct", "tool", "escalate", "failopen"):
        if turn.get("route") == key:
            _STATS[key] = _STATS.get(key, 0) + 1
    cfg_path = turn.pop("_metrics_path", "")
    if not cfg_path:
        return
    try:
        path = os.path.expanduser(cfg_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(turn, ensure_ascii=False) + "\n")
    except Exception as exc:
        logger.warning("[voice-gate] metrics write failed: %s", exc)


def stats_snapshot() -> dict:
    total = _STATS["turns"]
    return {
        "voice_gate": dict(_STATS),
        "routing_rate": {
            "turns": total,
            "direct": _STATS["direct"],
            "tool": _STATS["tool"],
            "escalate": _STATS["escalate"],
            "failopen": _STATS["failopen"],
            "escalation_rate": (round((_STATS["escalate"] + _STATS["failopen"]) / total, 3)
                                if total else None),
        },
    }


# -- The turn ---------------------------------------------------------------------------------

async def handle_turn(adapter, cfg: GateConfig, *, run_kwargs: dict, user_message: str,
                      history: list, completion_id: str, model_name: str, created: int,
                      session_id: str, gateway_session_key: Optional[str],
                      source: Optional[dict] = None, on_delta=None) -> Any:
    """Run one reflex-first voice turn and produce the chat-completion response.

    ``run_kwargs`` is exactly what the ordinary non-stream lane would have passed to
    ``_run_agent``; the escalate branch consumes it (minus any marker-model override).
    ``source`` is the ``hermes_ha`` body object the HA-side fork stamps per run
    (``{"device_id": ...}`` — the satellite that heard the input), the second half of
    the STALL-LOCAL source context beside the system-prompt ``[ha-src ...]`` marker.
    ``on_delta`` (GATE-STREAM) is a sync sink receiving spoken content pieces the
    moment they exist; when absent the turn behaves exactly as the buffered lane did.
    """
    from aiohttp import web
    t0 = time.monotonic()
    user_text = user_message if isinstance(user_message, str) else str(user_message)

    # STALL-LOCAL source context: marker (which agent was addressed) from the system
    # prompt, device (which mic heard) from the body. Strip the marker before any brain
    # sees the prompt — it is plumbing, not persona.
    prompt = str(run_kwargs.get("ephemeral_system_prompt") or "")
    marker = _parse_ha_src(prompt)
    cleaned = strip_ha_src(prompt)
    if cleaned != prompt:
        run_kwargs = dict(run_kwargs)
        run_kwargs["ephemeral_system_prompt"] = cleaned
    ha_src: dict = source if isinstance(source, dict) else {}

    headers = {"X-Hermes-Voice-Gate": "1"}
    if session_id:
        headers["X-Hermes-Session-Id"] = str(session_id)
    if gateway_session_key:
        headers["X-Hermes-Session-Key"] = str(gateway_session_key)

    snapshot = await truth_snapshot(cfg)
    system = (_REFLEX_SYSTEM
              + "\n\n" + envelope_clock()
              + "\nHouse device list:\n"
              + (snapshot or "(roster unavailable — escalate device questions)"))
    messages = [{"role": "system", "content": system}
                ] + _history_tail(history, user_text) + [{"role": "user", "content": user_text}]
    tools = [_EXECUTE_TOOL, _ESCALATE_TOOL]

    turn = {"ts": round(time.time(), 3), "route": "", "reflex_ms": 0, "total_ms": 0,
            "reflex_ms_rounds": [], "reflex_ttft_rounds": [], "first_delta_ms": 0,
            "tool_calls": [], "stall": "", "reason": "",
            "stall_target": "", "stall_voice": "", "stall_how": "", "stall_spoken": "",
            "session": str(session_id or ""), "user": user_text[:160],
            "_metrics_path": cfg.metrics_path}

    def finish(content: str, route: str, usage: Optional[dict] = None):
        turn["route"] = route
        turn["reflex_ms"] = sum(turn["reflex_ms_rounds"])
        turn["total_ms"] = int((time.monotonic() - t0) * 1000)
        _record(turn)
        logger.info("[voice-gate] %s in %dms (reflex %dms)%s", route, turn["total_ms"],
                    turn["reflex_ms"], f" reason={turn['reason']!r}" if turn["reason"] else "")
        return chat_response(completion_id, model_name, created, content, usage=usage, headers=headers)

    def _make_forwarder():
        """Per-round sync sink: forwards reflex deltas, deciding on the first non-blank
        character whether this reply may stream at all (GATE-STREAM).

        The F2 honesty guard is only trustworthy before a single character is spoken: a
        reply whose first character is ``[`` is held back entirely (today's buffered
        burst handles it), otherwise a ``[tool: ...]`` leakage would speak its own
        marker fragment on the way to the fail-open escalation.
        """
        state = {"guard": "", "pending": []}  # "" undecided | "on" streaming | "off" hold

        def forward(piece: str) -> None:
            if on_delta is None:
                return
            if state["guard"] == "on":
                on_delta(piece)
                return
            if state["guard"] == "off":
                return
            state["pending"].append(piece)
            joined = "".join(state["pending"]).lstrip()
            if not joined:
                return
            if joined.startswith("["):
                state["guard"] = "off"
                state["pending"] = []
                return
            state["guard"] = "on"
            buf = "".join(state["pending"])
            state["pending"] = []
            if not turn["first_delta_ms"]:
                turn["first_delta_ms"] = int((time.monotonic() - t0) * 1000)
            on_delta(buf)
        return forward

    def escalate_result(reason_note: str, *, failopen: bool = False):
        """Speak the stall on the waking device in the addressed agent's voice, then
        let the big brain answer as this turn's completion."""
        _STATS["tool_calls_escalate"] += 1
        turn["reason"] = reason_note or ""
        # STALL-LOCAL: source-device + session-voice routing (law: never the env pin
        # over a known source; voice = the agent the wake word addressed).
        target, voice, how = _stall_source(cfg, ha_src, marker)
        turn["stall_target"], turn["stall_voice"], turn["stall_how"] = target, voice, how
        refresher = None
        if cfg.stall_mode == "side":
            stall_text = _next_stall(cfg, "initial", turn["stall"])
            turn["stall_spoken"] = stall_text
            _speak_stall(cfg, stall_text, target, voice)
            if target and cfg.stall_refresh_seconds > 0 and cfg.stall_refresh_repeats > 0:
                refresher = _start_stall_refresher(cfg, target, voice)
        if cfg.stall_mode == "inline":
            run_kwargs_inline = dict(run_kwargs)
            run_kwargs_inline.pop("requested_model", None)
            big_kwargs = run_kwargs_inline
        else:
            big_kwargs = dict(run_kwargs)
            big_kwargs.pop("requested_model", None)  # the marker is a routing name, not a real model
        async def _big():
            t_big = time.monotonic()
            try:
                result, usage = await adapter._run_agent(**big_kwargs)
            except Exception as exc:  # the ordinary lane would 502 too; keep the voice honest
                logger.warning("[voice-gate] big brain raised: %s", exc)
                _STATS["reflex_errors"] += 0  # big-brain failures are lane failures, not reflex ones
                return finish("Sorry, I lost that one.", "failopen" if failopen else "escalate")
            content = (result or {}).get("final_response") or ""
            usage = usage or {}
            if not content:
                return finish("Sorry, I lost that one.", "failopen" if failopen else "escalate")
            if cfg.stall_mode == "inline" and (turn["stall"] or _DEFAULT_STALL):
                content = f"{turn.get('stall_spoken') or turn['stall'] or _DEFAULT_STALL} {content}"
            turn["big_ms"] = int((time.monotonic() - t_big) * 1000)
            if on_delta and content:
                # GATE-STREAM: the escalation answer is one end-of-turn chunk — it can
                # only exist once the big brain is done, and it queues (device media
                # queue, same tts entity) behind the side-channel stall, never over it.
                if not turn["first_delta_ms"]:
                    turn["first_delta_ms"] = int((time.monotonic() - t0) * 1000)
                on_delta(content)
            return finish(content, "failopen" if failopen else "escalate", usage)
        async def _big_with_floor():
            try:
                return await _big()
            finally:
                if refresher is not None:
                    refresher.cancel()  # answer owns the channel now; filler retires
        return _big_with_floor()

    # -- reflex rounds ---------------------------------------------------------------
    try:
        for round_no in range(_REFLEX_MAX_ROUNDS):
            t_ref = time.monotonic()
            data = await _reflex_llm(cfg, messages, tools,
                                     on_content=_make_forwarder() if on_delta else None)
            turn["reflex_ms_rounds"].append(int((time.monotonic() - t_ref) * 1000))
            turn["reflex_ttft_rounds"].append(int(data.get("_ttft_ms") or 0))
            msg = _first_choice(data)
            calls = msg.get("tool_calls") or []
            if not calls:
                content = (msg.get("content") or "").strip()
                if not content:
                    raise RuntimeError("reflex returned empty content without a tool call")
                # A readback after a executed service counts as the TOOL route (the reflex
                # acted on the house), not the pure-direct lane.
                if not turn["tool_calls"] and _TOOL_MARKER_RE.search(content):
                    # F2 honesty law: `direct` with a tool marker narrated an action it
                    # never called — an unearned success. Fail open to the big brain,
                    # which can actually earn it; never ship the fiction spoken.
                    turn["stall"] = _DEFAULT_STALL
                    return await escalate_result(f"direct tool-marker leakage: {content[:80]}",
                                                 failopen=True)
                return finish(content, "tool" if turn["tool_calls"] else "direct", data.get("usage"))

            call = calls[0]
            fn = (call.get("function") or {})
            name = fn.get("name") or ""
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except Exception:
                args = {}
            turn["tool_calls"].append(name)

            if name == "escalate":
                turn["stall"] = str(args.get("stall") or _DEFAULT_STALL)[:80]
                return await escalate_result(str(args.get("reason") or "")[:120])

            if name == "execute_services":
                _STATS["tool_calls_execute_services"] += 1
                domain = str(args.get("domain") or "")
                service = str(args.get("service") or "")
                sdata_raw = args.get("service_data")
                sdata: dict = dict(sdata_raw) if isinstance(sdata_raw, dict) else {}
                if not domain or not service or domain not in cfg.allowed_domains:
                    turn["stall"] = _DEFAULT_STALL
                    return await escalate_result(f"out-of-envelope service {domain}.{service}")
                try:
                    readback = await _ha_call_service(cfg, domain, service, sdata)
                except Exception as exc:
                    logger.warning("[voice-gate] service call failed: %s", exc)
                    turn["stall"] = _DEFAULT_STALL
                    invalidate_snapshot()  # partial application still lies as stale truth
                    return await escalate_result(f"service failed: {exc}")
                # WF-B1d H3: the house just changed — the cached truth dies here so the
                # next turn cannot read a pre-command snapshot and claim "already off"
                # over lights this very call switched.
                invalidate_snapshot()
                messages = messages + [
                    {"role": "assistant", "content": None,
                     "tool_calls": [{"id": call.get("id") or f"call_{round_no}",
                                     "type": "function",
                                     "function": {"name": name,
                                                  "arguments": fn.get("arguments") or "{}"}}]},
                    {"role": "tool", "tool_call_id": call.get("id") or f"call_{round_no}",
                     "content": readback},
                ]
                continue  # one readback round; a second tool call from here escalates

            turn["stall"] = _DEFAULT_STALL
            return await escalate_result(f"unknown reflex tool {name!r}")

        # Rounds exhausted without a spoken answer: honest escalation.
        turn["stall"] = _DEFAULT_STALL
        return await escalate_result("reflex rounds exhausted")
    except Exception as exc:
        logger.warning("[voice-gate] reflex pass failed (%s) — fail-open to big brain", exc)
        _STATS["reflex_errors"] += 1
        turn["stall"] = ""  # fail-open: no authored stall unless one was already chosen
        return await escalate_result(f"reflex error: {exc}", failopen=True)
