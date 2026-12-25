import asyncio
import json
import math
import os
import re
import struct
import threading
import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import httpx

from config.logger import setup_logging
from core.handle.sendAudioHandle import sendAudioMessage, send_tts_message
from core.providers.tools.device_mcp.mcp_handler import call_mcp_tool
from core.providers.tts.dto.dto import SentenceType
from core.providers.tts.eleven_v4 import ElevenLabsTTSError
from core.utils import opus_encoder_utils, pcm_encoder_utils
from core.utils.util import audio_to_conn_data, remove_punctuation_and_length, sanitize_tool_name

if TYPE_CHECKING:
    from core.connection import ConnectionHandler

TAG = __name__
logger = setup_logging()

DEFAULT_BRIDGE_URL = "http://127.0.0.1:18120/v1/turns"
DEFAULT_BRIDGE_TIMEOUT_S = 25.0
DEFAULT_IDLE_RESET_S = 120.0
MAX_BRIDGE_TEXT_UTF16 = 600

_DEFAULT_WAKE_PREFIX_RE = re.compile(
    r"^\s*你\s*好[\s，,、。！!：:]*顾\s*岚(?:[\s，,、。！？!?:：~～…—\-]*)",
    re.UNICODE,
)
_LEADING_TRIM_PUNCT_RE = re.compile(r"^[\s，,、。！？!?:：~～…—\-]+")

_EMOTION_BY_KIND = {
    "thinking": "thinking",
    "chat": "happy",
    "device": "happy",
    "scene": "happy",
    "memory_saved": "happy",
    "memory_updated": "happy",
    "clarify": "confused",
    "unavailable": "sad",
}

_VALID_DEVICE_EMOTIONS = frozenset({
    "neutral", "happy", "laughing", "funny", "sad", "angry", "crying", "loving",
    "embarrassed", "surprised", "shocked", "thinking", "winking", "cool",
    "relaxed", "delicious", "kissy", "confident", "sleepy", "silly", "confused",
})

_POSE_SEQUENCES = {
    "center": [(0, 15, 480)],
    "nod": [(0, 5, 360), (0, 50, 420), (0, 15, 380)],
    "shake": [(-45, 18, 360), (45, 18, 420), (-25, 18, 340), (0, 15, 340)],
    "look_left": [(-55, 18, 520)],
    "look_right": [(55, 18, 520)],
    "look_up": [(0, 55, 500)],
    "look_down": [(0, 5, 450)],
    "tilt_left": [(-35, 28, 480)],
    "tilt_right": [(35, 28, 480)],
}


def _clamp_int(value: Any, lo: int, hi: int, default: int) -> int:
    try:
        num = int(round(float(value)))
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, num))


def _resolve_mcp_tool(mcp_client: Any, original_name: str) -> Optional[str]:
    if mcp_client.has_tool(original_name):
        return original_name
    sanitized = sanitize_tool_name(original_name)
    if mcp_client.has_tool(sanitized):
        return sanitized
    for key, mapped in (getattr(mcp_client, "name_mapping", None) or {}).items():
        if mapped == original_name and mcp_client.has_tool(key):
            return key
    return None


async def _dispatch_device_actions(
    conn: "ConnectionHandler",
    *,
    turn_id: str,
    cancel_event: threading.Event,
    actions: list[dict[str, Any]],
) -> None:
    if not actions:
        return
    mcp_client = getattr(conn, "mcp_client", None)
    if mcp_client is None:
        return
    try:
        if not await mcp_client.is_ready():
            return
    except Exception:
        return

    neck_tool = _resolve_mcp_tool(mcp_client, "self.neck.set_angles")
    torque_tool = _resolve_mcp_tool(mcp_client, "self.neck.set_torque")
    volume_tool = _resolve_mcp_tool(mcp_client, "self.audio_speaker.set_volume")
    brightness_tool = _resolve_mcp_tool(mcp_client, "self.screen.set_brightness")

    for action in actions[:6]:
        if cancel_event.is_set() or conn.client_abort or conn.sentence_id != turn_id:
            return
        if not isinstance(action, dict):
            continue
        act_type = str(action.get("type") or "").strip().lower()
        try:
            if act_type == "pose":
                pose_name = str(action.get("pose") or "").strip().lower()
                steps = _POSE_SEQUENCES.get(pose_name)
                if not steps or not neck_tool:
                    continue
                for yaw, pitch, duration_ms in steps:
                    if cancel_event.is_set() or conn.client_abort or conn.sentence_id != turn_id:
                        return
                    await call_mcp_tool(
                        conn,
                        mcp_client,
                        neck_tool,
                        {"yaw": yaw, "pitch": pitch, "duration_ms": duration_ms},
                        timeout=5,
                    )
                    if len(steps) > 1:
                        await asyncio.sleep(max(0.14, duration_ms / 1000.0))
            elif act_type == "neck" and neck_tool:
                yaw = _clamp_int(action.get("yaw"), -90, 90, 0)
                pitch = _clamp_int(action.get("pitch"), 5, 85, 12)
                duration_ms = _clamp_int(action.get("duration_ms"), 120, 5000, 450)
                await call_mcp_tool(
                    conn,
                    mcp_client,
                    neck_tool,
                    {"yaw": yaw, "pitch": pitch, "duration_ms": duration_ms},
                    timeout=5,
                )
            elif act_type == "torque" and torque_tool:
                on = bool(action.get("on"))
                await call_mcp_tool(
                    conn,
                    mcp_client,
                    torque_tool,
                    {"on": on},
                    timeout=5,
                )
            elif act_type == "volume" and volume_tool:
                volume = _clamp_int(action.get("volume"), 0, 100, 70)
                await call_mcp_tool(
                    conn,
                    mcp_client,
                    volume_tool,
                    {"volume": volume},
                    timeout=5,
                )
            elif act_type == "brightness" and brightness_tool:
                brightness = _clamp_int(action.get("brightness"), 0, 100, 80)
                await call_mcp_tool(
                    conn,
                    mcp_client,
                    brightness_tool,
                    {"brightness": brightness},
                    timeout=5,
                )
        except Exception as exc:
            conn.logger.bind(tag=TAG).warning(
                f"Xinchao MCP action failed type={act_type} err={type(exc).__name__} turn_id={turn_id[:8]}"
            )

_VALID_KINDS = frozenset(_EMOTION_BY_KIND.keys()) | {"thinking"}


@dataclass
class XinchaoSessionState:
    """Per-connection wake-session and active-turn cancellation state."""

    session_id: Optional[str] = None
    last_activity_monotonic: float = 0.0
    active_turn_id: Optional[str] = None
    active_task: Optional[asyncio.Task] = None
    cancel_event: Optional[threading.Event] = None
    active_http_client: Optional[httpx.AsyncClient] = None
    pending_emotion: Optional[str] = None
    pending_actions: Optional[list] = None
    last_touch_voice_monotonic: float = 0.0


def get_xinchao_config(config: Optional[dict]) -> dict:
    if not isinstance(config, dict):
        return {}
    cfg = config.get("xinchao")
    return cfg if isinstance(cfg, dict) else {}


def is_xinchao_enabled(config: Optional[dict]) -> bool:
    cfg = get_xinchao_config(config)
    return bool(cfg.get("enabled", False))


def _get_state(conn: "ConnectionHandler") -> XinchaoSessionState:
    state = getattr(conn, "_xinchao_state", None)
    if state is None:
        state = XinchaoSessionState()
        conn._xinchao_state = state
    return state


def reset_xinchao_session(conn: "ConnectionHandler", reason: str = "reset") -> str:
    """Allocate a fresh UUID v4 wake session_id on wakeup, idle timeout, or disconnect."""
    state = _get_state(conn)
    state.session_id = str(uuid.uuid4())
    state.last_activity_monotonic = time.monotonic()
    conn.logger.bind(tag=TAG).info(
        f"Xinchao session rotated reason={reason} xinchao_session={state.session_id[:8]}"
    )
    return state.session_id


def get_or_rotate_session_id(conn: "ConnectionHandler", *, force_new: bool = False) -> str:
    state = _get_state(conn)
    cfg = get_xinchao_config(getattr(conn, "config", None))
    idle_reset_s = float(cfg.get("idle_reset_seconds", DEFAULT_IDLE_RESET_S) or DEFAULT_IDLE_RESET_S)
    now = time.monotonic()
    expired = (
        state.session_id is not None
        and state.last_activity_monotonic > 0
        and (now - state.last_activity_monotonic) >= idle_reset_s
    )
    if force_new or state.session_id is None:
        return reset_xinchao_session(conn, reason="wakeup" if force_new else "initial")
    if expired:
        return reset_xinchao_session(conn, reason="idle_timeout")
    state.last_activity_monotonic = now
    return state.session_id


def extract_user_text(raw_text: Any) -> str:
    """Extract spoken utterance text from string or JSON-wrapped ASR result."""
    if raw_text is None:
        return ""
    if isinstance(raw_text, dict):
        return str(raw_text.get("content") or "").strip()
    text = str(raw_text).strip()
    if text.startswith("{") and text.endswith("}"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return str(parsed.get("content") or "").strip()
        except (ValueError, TypeError):
            pass
    return text


def strip_leading_wake_word(text: str, wake_words: Optional[list[str]] = None) -> tuple[bool, str]:
    """Strip a leading wake word once and return (had_wake_prefix, remaining_text)."""
    if not text:
        return False, ""
    cleaned = str(text).strip()
    if not cleaned:
        return False, ""

    m = _DEFAULT_WAKE_PREFIX_RE.match(cleaned)
    if m:
        rest = _LEADING_TRIM_PUNCT_RE.sub("", cleaned[m.end():]).strip()
        rest_len, _ = remove_punctuation_and_length(rest)
        return True, rest if rest_len > 0 else ""

    for word in wake_words or ("你好顾岚",):
        w = str(word or "").strip()
        if not w:
            continue
        if cleaned == w:
            return True, ""
        if cleaned.startswith(w):
            rest = _LEADING_TRIM_PUNCT_RE.sub("", cleaned[len(w):]).strip()
            rest_len, _ = remove_punctuation_and_length(rest)
            return True, rest if rest_len > 0 else ""
        _, no_punct_text = remove_punctuation_and_length(cleaned)
        _, no_punct_word = remove_punctuation_and_length(w)
        if no_punct_word and no_punct_text == no_punct_word:
            return True, ""

    return False, cleaned


def _truncate_utf16(text: str, max_units: int = MAX_BRIDGE_TEXT_UTF16) -> str:
    """Truncate cleanly to at most max_units UTF-16 code units without splitting surrogates."""
    encoded = text.encode("utf-16-le")
    if len(encoded) // 2 <= max_units:
        return text
    cut = encoded[: max_units * 2]
    # Avoid trailing unpaired high surrogate (0xD800..0xDBFF)
    if len(cut) >= 2:
        last_unit = int.from_bytes(cut[-2:], "little")
        if 0xD800 <= last_unit <= 0xDBFF:
            cut = cut[:-2]
    return cut.decode("utf-16-le", errors="ignore").strip()


def _generate_ready_chime_frames(conn: "ConnectionHandler") -> list[bytes]:
    """Generate a brief two-tone ready chime encoded for the connection's audio format."""
    sample_rate = int(getattr(conn, "sample_rate", 24000) or 24000)
    is_opus = getattr(conn, "audio_format", "opus") != "pcm"
    # Two soft tones (587 Hz -> 880 Hz), ~180 ms total
    pcm_samples = bytearray()
    segments = ((587.33, 0.08), (0.0, 0.02), (880.0, 0.08))
    for freq, dur in segments:
        count = int(sample_rate * dur)
        for i in range(count):
            if freq <= 0.0:
                val = 0
            else:
                fade_in = min(1.0, i / max(1, int(sample_rate * 0.01)))
                fade_out = min(1.0, (count - i) / max(1, int(sample_rate * 0.015)))
                env = min(fade_in, fade_out)
                val = int(round(3600.0 * env * math.sin(2.0 * math.pi * freq * (i / sample_rate))))
            pcm_samples.extend(struct.pack("<h", val))

    frames: list[bytes] = []
    if is_opus:
        encoder = opus_encoder_utils.OpusEncoderUtils(sample_rate=sample_rate, channels=1, frame_size_ms=60)
    else:
        encoder = pcm_encoder_utils.PcmFrameEncoder(sample_rate=sample_rate, channels=1, frame_size_ms=60)
    try:
        encoder.encode_pcm_to_opus_stream(bytes(pcm_samples), end_of_stream=True, callback=frames.append)
    finally:
        encoder.close()
    return frames


async def _send_llm_state(
    conn: "ConnectionHandler",
    *,
    emotion: str,
    kind: Optional[str] = None,
    text: str = "",
) -> None:
    payload: dict[str, Any] = {
        "type": "llm",
        "emotion": emotion,
        "text": text,
        "session_id": conn.session_id,
    }
    if kind:
        payload["kind"] = kind
    try:
        await conn.websocket.send(json.dumps(payload, ensure_ascii=False))
    except Exception:
        pass


async def _send_stt_only(conn: "ConnectionHandler", text: str) -> None:
    try:
        await conn.websocket.send(
            json.dumps(
                {"type": "stt", "text": text, "session_id": conn.session_id},
                ensure_ascii=False,
            )
        )
    except Exception:
        pass


async def cancel_xinchao_turn(conn: "ConnectionHandler") -> None:
    """Abort any active Xinchao bridge call and ElevenLabs v4 stream immediately."""
    state = _get_state(conn)
    state.active_turn_id = None
    if state.cancel_event is not None:
        state.cancel_event.set()
    if state.active_task is not None and not state.active_task.done():
        current = asyncio.current_task()
        if state.active_task is not current:
            state.active_task.cancel()
    client = state.active_http_client
    state.active_http_client = None
    if client is not None:
        asyncio.create_task(client.aclose())
    tts = getattr(conn, "tts", None)
    if tts is not None and hasattr(tts, "cancel_active_turn"):
        tts.cancel_active_turn()


async def _wait_for_tts_ready(conn: "ConnectionHandler", timeout_s: float = 3.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        tts = getattr(conn, "tts", None)
        if tts is not None and getattr(tts, "conn", None) is not None:
            return tts
        await asyncio.sleep(0.05)
    tts = getattr(conn, "tts", None)
    if tts is not None and getattr(tts, "conn", None) is not None:
        return tts
    return None


async def play_ready_cue(conn: "ConnectionHandler", wake_text: str = "你好顾岚") -> None:
    """Play a brief ready cue without contacting Xinchao/LLM when only the wake word was heard."""
    await cancel_xinchao_turn(conn)
    conn.clear_queues()
    if isinstance(getattr(conn, "audio_flow_control", None), dict):
        conn.audio_flow_control["sentence_id"] = None
    conn.client_abort = False
    turn_id = str(uuid.uuid4())
    conn.sentence_id = turn_id

    cfg = get_xinchao_config(conn.config)
    audio_path = str(cfg.get("ready_reply_audio") or "").strip()
    packets: list[bytes] = []
    if audio_path and os.path.isfile(audio_path):
        try:
            packets = await audio_to_conn_data(conn, audio_path)
        except Exception:
            packets = []
    if not packets:
        packets = _generate_ready_chime_frames(conn)

    tts = await _wait_for_tts_ready(conn)
    if tts is None:
        await send_tts_message(conn, "start", sentence_id=turn_id)
        conn.client_is_speaking = True
        await send_tts_message(conn, "stop", sentence_id=turn_id)
        return

    await _send_stt_only(conn, wake_text)
    await _send_llm_state(conn, emotion="happy", kind="chat")
    conn.client_is_speaking = True
    await send_tts_message(conn, "start", sentence_id=turn_id)
    tts.tts_audio_queue.put((SentenceType.FIRST, [], "", turn_id))
    for pkt in packets:
        tts.tts_audio_queue.put((SentenceType.MIDDLE, pkt, None, turn_id))
    tts.tts_audio_queue.put((SentenceType.LAST, [], None, turn_id))


async def handle_wake_detect(conn: "ConnectionHandler", raw_text: str) -> bool:
    """Handle `listen/detect` wake notifications under the Xinchao route."""
    if not is_xinchao_enabled(getattr(conn, "config", None)):
        return False

    cfg = get_xinchao_config(conn.config)
    wake_words = cfg.get("wake_words") or conn.config.get("wakeup_words") or ["你好顾岚"]
    text = extract_user_text(raw_text)
    has_wake, remainder = strip_leading_wake_word(text, wake_words)

    if has_wake:
        reset_xinchao_session(conn, reason="wake_detect")
        if not remainder:
            await play_ready_cue(conn, wake_text=text or "你好顾岚")
            return True
        await route_xinchao_utterance(conn, remainder, force_new_session=False)
        return True

    # Non-wake detect text goes through the same sanitized Xinchao route.
    await route_xinchao_utterance(conn, text, force_new_session=False)
    return True


async def _call_bridge(
    conn: "ConnectionHandler",
    state: XinchaoSessionState,
    *,
    wakeup_session_id: str,
    turn_id: str,
    text: str,
) -> tuple[str, str, Optional[str]]:
    """Call StackChan Node bridge `/v1/turns`. Returns (kind, reply_text, error_category)."""
    cfg = get_xinchao_config(conn.config)
    bridge_url = str(
        cfg.get("bridge_url") or os.environ.get("STACKCHAN_BRIDGE_URL") or DEFAULT_BRIDGE_URL
    ).strip()
    raw_token = str(cfg.get("bridge_token") or "").strip()
    if raw_token.startswith("${") and raw_token.endswith("}") and len(raw_token) > 3:
        bridge_token = str(os.environ.get(raw_token[2:-1], "") or "").strip()
    else:
        bridge_token = raw_token or str(os.environ.get("STACKCHAN_BRIDGE_TOKEN") or "").strip()
    timeout_s = float(cfg.get("timeout_seconds", DEFAULT_BRIDGE_TIMEOUT_S) or DEFAULT_BRIDGE_TIMEOUT_S)
    unavailable_text = str(
        cfg.get("unavailable_text") or "我现在连不上记忆服务，等会儿再试好吗。"
    ).strip()

    if not bridge_token:
        conn.logger.bind(tag=TAG).error("Xinchao bridge token is not configured")
        return "unavailable", unavailable_text, "config"

    headers = {
        "Authorization": f"Bearer {bridge_token}",
        "Content-Type": "application/json",
    }
    body = {
        "session_id": wakeup_session_id,
        "turn_id": turn_id,
        "text": _truncate_utf16(text),
    }

    t0 = time.monotonic()
    client_factory = cfg.get("http_client_factory")
    if callable(client_factory):
        client = client_factory()
    else:
        client = httpx.AsyncClient(timeout=timeout_s)
    state.active_http_client = client
    try:
        resp = await client.post(bridge_url, headers=headers, json=body)
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        conn.logger.bind(tag=TAG).info(
            f"Xinchao bridge status={resp.status_code} elapsed_ms={elapsed_ms} turn_id={turn_id[:8]}"
        )
        if resp.status_code != 200:
            return "unavailable", unavailable_text, f"http_{resp.status_code}"
        data = resp.json()
        kind = str(data.get("kind") or "chat").strip()
        if kind not in _VALID_KINDS or kind == "thinking":
            kind = "chat"
        reply_text = str(data.get("text") or "").strip() or unavailable_text
        raw_emotion = str(data.get("emotion") or "").strip().lower()
        state.pending_emotion = raw_emotion if raw_emotion in _VALID_DEVICE_EMOTIONS else None
        raw_actions = data.get("actions")
        state.pending_actions = raw_actions[:6] if isinstance(raw_actions, list) else []
        if state.pending_emotion or state.pending_actions:
            conn.logger.bind(tag=TAG).info(
                f"Xinchao actions turn_id={turn_id[:8]} emotion={state.pending_emotion} count={len(state.pending_actions)}"
            )
        return kind, reply_text, None
    except asyncio.CancelledError:
        raise
    except httpx.TimeoutException:
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        conn.logger.bind(tag=TAG).warning(
            f"Xinchao bridge timeout elapsed_ms={elapsed_ms} turn_id={turn_id[:8]}"
        )
        return "unavailable", unavailable_text, "timeout"
    except httpx.HTTPError as exc:
        conn.logger.bind(tag=TAG).error(
            f"Xinchao bridge network error={type(exc).__name__} turn_id={turn_id[:8]}"
        )
        return "unavailable", unavailable_text, "network"
    except ValueError:
        conn.logger.bind(tag=TAG).error(f"Xinchao bridge returned invalid JSON turn_id={turn_id[:8]}")
        return "unavailable", unavailable_text, "invalid_json"
    finally:
        if state.active_http_client is client:
            state.active_http_client = None
        try:
            await client.aclose()
        except Exception:
            pass


async def _run_turn(
    conn: "ConnectionHandler",
    *,
    wakeup_session_id: str,
    turn_id: str,
    user_text: str,
) -> None:
    state = _get_state(conn)
    cancel_event = threading.Event()
    state.cancel_event = cancel_event
    state.active_turn_id = turn_id

    try:
        await _send_stt_only(conn, user_text)
        await _send_llm_state(conn, emotion="thinking", kind="thinking")

        kind, reply_text, _ = await _call_bridge(
            conn,
            state,
            wakeup_session_id=wakeup_session_id,
            turn_id=turn_id,
            text=user_text,
        )

        if conn.client_abort or conn.sentence_id != turn_id or conn.stop_event.is_set() or cancel_event.is_set():
            return

        tts = await _wait_for_tts_ready(conn)
        if tts is None:
            await _send_llm_state(conn, emotion="sad", kind="unavailable")
            await send_tts_message(conn, "start", sentence_id=turn_id)
            conn.client_is_speaking = True
            await send_tts_message(conn, "stop", sentence_id=turn_id)
            return

        cfg = get_xinchao_config(getattr(conn, "config", None))
        bridge_emotion = getattr(state, "pending_emotion", None)
        bridge_actions = list(getattr(state, "pending_actions", None) or [])
        state.pending_emotion = None
        state.pending_actions = []
        emotion = bridge_emotion or _EMOTION_BY_KIND.get(kind, "happy")
        loop = asyncio.get_running_loop()
        first_started = False
        buffer_full_sentence = bool(cfg.get("tts_buffer_full_sentence", True))
        prebuf_target = max(1, int(cfg.get("tts_prebuffer_frames", 10) or 10))
        prebuf_frames: list[bytes] = []

        def _split_tts_sentences(text: str, max_single_chars: int = 60, min_chunk_chars: int = 12) -> list[str]:
            stripped = str(text or "").strip()
            if not stripped:
                return []
            if len(stripped) <= max_single_chars:
                return [stripped]
            parts = re.split(r"(?<=[。！？；\n])", stripped)
            merged: list[str] = []
            buf = ""
            for part in parts:
                p = part.strip()
                if not p:
                    continue
                buf = f"{buf}{p}" if buf else p
                if len(buf) >= min_chunk_chars:
                    merged.append(buf)
                    buf = ""
            if buf:
                if merged:
                    merged[-1] += buf
                else:
                    merged.append(buf)
            return merged or [stripped]

        def start_and_flush_frames(frames: list[bytes]) -> None:
            nonlocal first_started
            if cancel_event.is_set() or conn.client_abort or conn.sentence_id != turn_id:
                return
            if not first_started:
                first_started = True

                async def _begin_speaking() -> None:
                    if conn.client_abort or conn.sentence_id != turn_id:
                        return
                    await _send_llm_state(conn, emotion=emotion, kind=kind)
                    if bridge_actions:
                        asyncio.create_task(
                            _dispatch_device_actions(
                                conn,
                                turn_id=turn_id,
                                cancel_event=cancel_event,
                                actions=bridge_actions,
                            )
                        )
                    conn.client_is_speaking = True
                    await send_tts_message(conn, "start", sentence_id=turn_id)
                    # Let ESP32 main task apply the scheduled state transition before burst prebuffer frames arrive.
                    await asyncio.sleep(0.06)

                asyncio.run_coroutine_threadsafe(_begin_speaking(), loop).result(timeout=5.0)
                tts.tts_audio_queue.put((SentenceType.FIRST, [], reply_text, turn_id))
            for buffered in frames:
                if cancel_event.is_set() or conn.client_abort or conn.sentence_id != turn_id:
                    break
                tts.tts_audio_queue.put((SentenceType.MIDDLE, buffered, None, turn_id))

        def start_and_flush_prebuf() -> None:
            if not prebuf_frames:
                return
            chunk = list(prebuf_frames)
            prebuf_frames.clear()
            start_and_flush_frames(chunk)

        def on_frame(encoded_bytes: bytes) -> None:
            if cancel_event.is_set() or conn.client_abort or conn.sentence_id != turn_id:
                return
            if buffer_full_sentence or not first_started:
                prebuf_frames.append(encoded_bytes)
                if not buffer_full_sentence and len(prebuf_frames) >= prebuf_target:
                    start_and_flush_prebuf()
                return
            tts.tts_audio_queue.put((SentenceType.MIDDLE, encoded_bytes, None, turn_id))

        try:
            segments = _split_tts_sentences(reply_text) if buffer_full_sentence else [reply_text]
            for seg in segments:
                if cancel_event.is_set() or conn.client_abort or conn.sentence_id != turn_id:
                    return
                if hasattr(tts, "stream_pcm_to_frames"):
                    await asyncio.to_thread(
                        tts.stream_pcm_to_frames,
                        seg,
                        on_frame,
                        turn_id,
                        None,
                        cancel_event,
                        getattr(conn, "sample_rate", 24000),
                        getattr(conn, "audio_format", "opus") != "pcm",
                    )
                else:
                    frames = await asyncio.to_thread(tts.to_tts, seg)
                    if not frames and not first_started and not prebuf_frames:
                        raise ElevenLabsTTSError("empty_audio", None, "Fallback TTS returned empty audio")
                    for pkt in frames:
                        on_frame(pkt)
                if prebuf_frames:
                    await asyncio.to_thread(start_and_flush_prebuf)
        except ElevenLabsTTSError as err:
            conn.logger.bind(tag=TAG).error(
                f"Xinchao TTS failed category={err.category} status={err.status_code} turn_id={turn_id[:8]}"
            )
            if conn.client_abort or conn.sentence_id != turn_id or cancel_event.is_set():
                return
            if not first_started:
                await _send_llm_state(conn, emotion="sad", kind="unavailable")
                await send_tts_message(conn, "start", sentence_id=turn_id)
                conn.client_is_speaking = True
                await send_tts_message(conn, "stop", sentence_id=turn_id)
            else:
                tts.tts_audio_queue.put((SentenceType.LAST, [], None, turn_id))
            return

        if conn.client_abort or conn.sentence_id != turn_id or cancel_event.is_set():
            return

        if first_started:
            tts.tts_audio_queue.put((SentenceType.LAST, [], None, turn_id))
        else:
            await _send_llm_state(conn, emotion="sad", kind="unavailable")
            await send_tts_message(conn, "start", sentence_id=turn_id)
            conn.client_is_speaking = True
            await send_tts_message(conn, "stop", sentence_id=turn_id)

    except asyncio.CancelledError:
        cancel_event.set()
        raise
    finally:
        if state.active_turn_id == turn_id:
            state.active_turn_id = None
            state.cancel_event = None
        if state.active_task is asyncio.current_task():
            state.active_task = None


async def handle_xinchao_touch(conn: "ConnectionHandler", params: dict) -> bool:
    """Rate-limited handler for MCP notifications/touch events routed into Xinchao."""
    if not is_xinchao_enabled(getattr(conn, "config", None)):
        return False
    cfg = get_xinchao_config(getattr(conn, "config", None))
    if not bool(cfg.get("touch_voice_enabled", True)):
        return False
    state = _get_state(conn)
    if getattr(conn, "client_is_speaking", False) or state.active_turn_id is not None:
        return False
    cooldown_s = max(2.0, float(cfg.get("touch_voice_cooldown_seconds", 15.0) or 15.0))
    now_m = time.monotonic()
    if state.last_touch_voice_monotonic > 0.0 and (now_m - state.last_touch_voice_monotonic) < cooldown_s:
        conn.logger.bind(tag=TAG).debug("Xinchao touch voice skipped due to cooldown")
        return False

    zone = str(params.get("zone") or "").strip().lower()
    gesture = str(params.get("gesture") or "").strip().lower()
    text_by_gesture = {
        "head_stroke": "[互动事件] 用户刚刚轻轻抚摸了你的头顶。",
        "head_tap": "[互动事件] 用户刚刚轻轻拍了拍你的头顶。",
        "face_stroke": "[互动事件] 用户刚刚轻轻摸了摸你的脸。",
        "face_long_press": "[互动事件] 用户刚刚长按了你的脸屏幕。",
        "face_tap": "[互动事件] 用户刚刚轻戳了你的脸屏幕。",
    }
    event_text = text_by_gesture.get(gesture)
    if not event_text:
        event_text = (
            "[互动事件] 用户刚刚摸了摸你的头顶。"
            if zone == "head"
            else "[互动事件] 用户刚刚轻轻摸了摸你的脸。"
        )
    state.last_touch_voice_monotonic = now_m
    conn.logger.bind(tag=TAG).info(f"Xinchao touch event zone={zone} gesture={gesture}")
    return await route_xinchao_utterance(conn, event_text)


async def route_xinchao_utterance(
    conn: "ConnectionHandler",
    raw_text: Any,
    *,
    force_new_session: bool = False,
) -> bool:
    """Route a real final user utterance through Xinchao -> ElevenLabs v4.

    Returns True when the Xinchao route handled (or suppressed) the input,
    False only when Xinchao mode is disabled.
    """
    if not is_xinchao_enabled(getattr(conn, "config", None)):
        return False

    # Ignore internal idle-farewell prompts if triggered while closing.
    if getattr(conn, "close_after_chat", False):
        await conn.close()
        return True

    text = extract_user_text(raw_text)
    text_len, no_punct = remove_punctuation_and_length(text)
    if text_len <= 0:
        return True

    # Exit command closes connection cleanly without triggering memory writes or LLM calls.
    for cmd in getattr(conn, "cmd_exit", ()) or ():
        if no_punct == cmd:
            reset_xinchao_session(conn, reason="exit_command")
            await cancel_xinchao_turn(conn)
            await _send_stt_only(conn, cmd)
            await conn.close()
            return True

    cfg = get_xinchao_config(conn.config)
    wake_words = cfg.get("wake_words") or conn.config.get("wakeup_words") or ["你好顾岚"]
    has_wake, stripped = strip_leading_wake_word(text, wake_words)

    if has_wake:
        wakeup_session_id = reset_xinchao_session(conn, reason="asr_wakeup")
        if not stripped:
            await play_ready_cue(conn, wake_text=text)
            return True
        user_text = stripped
    else:
        wakeup_session_id = get_or_rotate_session_id(conn, force_new=force_new_session)
        user_text = text

    await cancel_xinchao_turn(conn)
    conn.clear_queues()
    if isinstance(getattr(conn, "audio_flow_control", None), dict):
        conn.audio_flow_control["sentence_id"] = None
    conn.client_abort = False

    turn_id = str(uuid.uuid4())
    conn.sentence_id = turn_id

    conn.logger.bind(tag=TAG).info(
        f"Xinchao turn start xinchao_session={wakeup_session_id[:8]} turn_id={turn_id[:8]} text_len={len(user_text)}"
    )

    state = _get_state(conn)
    task = asyncio.create_task(
        _run_turn(
            conn,
            wakeup_session_id=wakeup_session_id,
            turn_id=turn_id,
            user_text=user_text,
        )
    )
    state.active_task = task
    return True
