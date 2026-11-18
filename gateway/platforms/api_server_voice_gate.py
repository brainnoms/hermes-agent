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

Env (all read per request; no restart needed to retune):
  API_SERVER_VOICE_GATE_MODEL            marker model name ("" disables the gate)
  API_SERVER_VOICE_GATE_PROVIDER         provider-catalog name for the reflex LLM
  API_SERVER_VOICE_GATE_LLM              reflex model id
  API_SERVER_VOICE_GATE_TIMEOUT          reflex HTTP timeout seconds (default 7.0)
  API_SERVER_VOICE_GATE_HA_URL / _TOKEN  HA REST base + bearer (default HASS_URL/HASS_TOKEN)
  API_SERVER_VOICE_GATE_STALL_MODE       side | inline | off   (default side)
  API_SERVER_VOICE_GATE_STALL_ENTITY     tts entity for the stall (required for side)
  API_SERVER_VOICE_GATE_STALL_TARGET     media_player to speak the stall on (required for side)
  API_SERVER_VOICE_GATE_ALLOWED_DOMAINS  execute_services domain allowlist
  API_SERVER_VOICE_GATE_METRICS          JSONL path (~ expanded; empty disables the file)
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
    allowed_domains: frozenset = field(default_factory=lambda: frozenset(
        {"light", "switch", "scene", "media_player", "lock", "cover", "fan", "vacuum", "climate"}))
    metrics_path: str = ""

    def enabled(self) -> bool:
        return bool(self.marker)


def load_config() -> GateConfig:
    domains = os.environ.get("API_SERVER_VOICE_GATE_ALLOWED_DOMAINS", "")
    allowed = frozenset(d.strip() for d in domains.split(",") if d.strip()) or GateConfig().allowed_domains
    try:
        timeout = float(os.environ.get("API_SERVER_VOICE_GATE_TIMEOUT", "7.0"))
    except ValueError:
        timeout = 7.0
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
        allowed_domains=allowed,
        metrics_path=os.environ.get(
            "API_SERVER_VOICE_GATE_METRICS", "~/.hermes/logs/voice_gate.jsonl").strip(),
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


async def _reflex_llm(cfg: GateConfig, messages: list[dict], tools: list[dict]) -> dict:
    """One raw OpenAI chat-completions call on the provider catalog. Raises on any failure."""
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
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    async with aiohttp.ClientSession() as session:
        async with session.post(base + "/chat/completions", json=body,
                                headers={"Authorization": f"Bearer {key}"},
                                timeout=aiohttp.ClientTimeout(total=cfg.timeout)) as resp:
            if resp.status != 200:
                text = (await resp.text())[:300]
                raise RuntimeError(f"reflex LLM HTTP {resp.status}: {text}")
            data = await resp.json()
    return data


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

def _speak_stall(cfg: GateConfig, text: str) -> None:
    """Fire-and-forget tts.speak to the stall target (same TTS entity as the pipeline answer).
    Returns once scheduled; errors land in stats + log, never in the turn."""
    if cfg.stall_mode != "side" or not cfg.stall_entity or not cfg.stall_target:
        return
    async def _run():
        import aiohttp
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                        cfg.ha_url.rstrip("/") + "/api/services/tts/speak",
                        json={"entity_id": cfg.stall_entity,
                              "media_player_entity_id": cfg.stall_target,
                              "message": text},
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
                      session_id: str, gateway_session_key: Optional[str]) -> Any:
    """Run one reflex-first voice turn and produce the chat-completion response.

    ``run_kwargs`` is exactly what the ordinary non-stream lane would have passed to
    ``_run_agent``; the escalate branch consumes it (minus any marker-model override).
    """
    from aiohttp import web
    t0 = time.monotonic()
    user_text = user_message if isinstance(user_message, str) else str(user_message)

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
            "reflex_ms_rounds": [], "tool_calls": [], "stall": "", "reason": "",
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

    def escalate_result(reason_note: str, *, failopen: bool = False):
        """Speak the authored stall, then let the big brain answer as this turn's completion."""
        _STATS["tool_calls_escalate"] += 1
        turn["reason"] = reason_note or ""
        _speak_stall(cfg, turn["stall"] or _DEFAULT_STALL)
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
                content = f"{turn['stall'] or _DEFAULT_STALL} {content}"
            turn["big_ms"] = int((time.monotonic() - t_big) * 1000)
            return finish(content, "failopen" if failopen else "escalate", usage)
        return _big()

    # -- reflex rounds ---------------------------------------------------------------
    try:
        for round_no in range(_REFLEX_MAX_ROUNDS):
            t_ref = time.monotonic()
            data = await _reflex_llm(cfg, messages, tools)
            turn["reflex_ms_rounds"].append(int((time.monotonic() - t_ref) * 1000))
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
