import asyncio
import os
import queue
import re
import threading
import time
import traceback
import wave
from typing import Callable, Optional

import httpx
import numpy as np

from config.logger import setup_logging
from core.providers.tts.base import TTSProviderBase
from core.providers.tts.dto.dto import ContentType, InterfaceType, SentenceType
from core.utils import opus_encoder_utils, pcm_encoder_utils, textUtils
from core.utils.tts import MarkdownCleaner

TAG = __name__
logger = setup_logging()

_PCM_FORMAT_RATES = {
    "pcm_8000": 8000,
    "pcm_16000": 16000,
    "pcm_22050": 22050,
    "pcm_24000": 24000,
    "pcm_44100": 44100,
    "pcm_48000": 48000,
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>\n]{1,64}>")
_WHITESPACE_RE = re.compile(r"\s+")


class ElevenLabsTTSError(RuntimeError):
    """Structured error from ElevenLabs v4 TTS without sensitive data."""

    def __init__(self, category: str, status_code: Optional[int], message: str):
        super().__init__(message)
        self.category = category
        self.status_code = status_code


def clean_tts_text(
    text: str,
    correct_words_pattern: Optional[re.Pattern] = None,
    correct_words: Optional[dict] = None,
) -> str:
    """Clean Markdown, URLs, tags, emoji, and extra whitespace for speech synthesis."""
    if not text:
        return ""
    cleaned = MarkdownCleaner.clean_markdown(str(text))
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    if correct_words_pattern and correct_words:
        cleaned = correct_words_pattern.sub(lambda m: correct_words[m.group(0)], cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def _resample_s16le(pcm_bytes: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Resample mono S16LE PCM if src_rate != dst_rate."""
    if not pcm_bytes or src_rate == dst_rate:
        return pcm_bytes
    usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable_len <= 0:
        return b""
    samples = np.frombuffer(pcm_bytes[:usable_len], dtype=np.int16)
    if samples.size == 0:
        return b""
    dst_count = max(1, int(round(samples.size * float(dst_rate) / float(src_rate))))
    src_positions = np.linspace(0, samples.size - 1, num=samples.size, dtype=np.float64)
    dst_positions = np.linspace(0, samples.size - 1, num=dst_count, dtype=np.float64)
    resampled = np.interp(dst_positions, src_positions, samples.astype(np.float64))
    return np.clip(np.rint(resampled), -32768, 32767).astype(np.int16).tobytes()


def _resolve_secret(value: Optional[str], env_name: str) -> str:
    raw = str(value or "").strip()
    if raw.startswith("${") and raw.endswith("}") and len(raw) > 3:
        return str(os.environ.get(raw[2:-1], "") or "").strip()
    return raw or str(os.environ.get(env_name, "") or "").strip()


def _is_placeholder(value: str) -> bool:
    if not value:
        return True
    stripped = str(value).strip()
    if not stripped:
        return True
    lower = stripped.lower()
    return (
        "你的" in stripped
        or stripped.startswith("<")
        or stripped.startswith("${")
        or "your-" in lower
        or "placeholder" in lower
    )


class TTSProvider(TTSProviderBase):
    """Streaming ElevenLabs v4 TTS provider (`pcm_24000` -> per-turn Opus/PCM frames)."""

    def __init__(self, config, delete_audio_file=True):
        super().__init__(config, delete_audio_file)
        self.interface_type = InterfaceType.SINGLE_STREAM
        self.audio_file_type = "pcm"

        self.api_key = _resolve_secret(config.get("api_key"), "ELEVENLABS_API_KEY")
        self.voice_id = _resolve_secret(
            config.get("private_voice") or config.get("voice_id"),
            "ELEVENLABS_VOICE_ID",
        )
        self.voice = self.voice_id or "default"
        self.model_id = str(config.get("model_id") or "eleven_v4").strip()
        self.language_code = str(config.get("language_code", "zh") or "").strip()
        self.output_format = str(config.get("output_format") or "pcm_24000").strip().lower()
        self.base_url = str(config.get("base_url") or "https://api.elevenlabs.io").strip().rstrip("/")
        self.voice_settings = (
            dict(config["voice_settings"])
            if isinstance(config.get("voice_settings"), dict)
            else None
        )
        self.optimize_streaming_latency = config.get("optimize_streaming_latency")
        self.apply_text_normalization = config.get("apply_text_normalization")
        self.connect_timeout = float(config.get("connect_timeout", min(5.0, self.tts_timeout)))
        self.read_timeout = float(config.get("read_timeout", self.tts_timeout))

        self._turn_lock = threading.Lock()
        self._client_lock = threading.Lock()
        self._shared_client: Optional[httpx.Client] = None
        self._active_cancel_event: Optional[threading.Event] = None
        self._active_response: Optional[httpx.Response] = None
        self._active_turn_id: Optional[str] = None
        self._http_client_factory = config.get("http_client_factory")

    def parse_output_format_sample_rate(self) -> int:
        rate = _PCM_FORMAT_RATES.get(self.output_format)
        if rate is None:
            raise ElevenLabsTTSError(
                "config",
                None,
                f"Unsupported ElevenLabs output_format={self.output_format!r}; expected one of {sorted(_PCM_FORMAT_RATES)}",
            )
        return rate

    def validate_configuration(self) -> None:
        self.parse_output_format_sample_rate()
        if _is_placeholder(self.api_key):
            raise ElevenLabsTTSError("config", None, "ElevenLabs api_key is missing or placeholder")
        if _is_placeholder(self.voice_id):
            raise ElevenLabsTTSError("config", None, "ElevenLabs voice_id is missing or placeholder")
        if not self.model_id:
            raise ElevenLabsTTSError("config", None, "ElevenLabs model_id is required")

    def _build_headers(self) -> dict:
        return {
            "xi-api-key": self.api_key,
            "Content-Type": "application/json",
            "Accept": "application/octet-stream",
        }

    def _build_client(self) -> httpx.Client:
        if callable(self._http_client_factory):
            return self._http_client_factory()
        timeout = httpx.Timeout(
            connect=self.connect_timeout,
            read=self.read_timeout,
            write=self.connect_timeout,
            pool=self.connect_timeout,
        )
        return httpx.Client(timeout=timeout)

    def _acquire_shared_client(self) -> tuple[httpx.Client, bool]:
        """Return (client, owns_client) reusing a keep-alive HTTP client when no custom factory is set."""
        if callable(self._http_client_factory):
            return self._http_client_factory(), True
        with self._client_lock:
            if self._shared_client is None or self._shared_client.is_closed:
                self._shared_client = self._build_client()
            return self._shared_client, False

    def _reset_shared_client(self) -> None:
        with self._client_lock:
            client = self._shared_client
            self._shared_client = None
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

    def verify_remote_resources(self, client: Optional[httpx.Client] = None) -> dict:
        """Startup self-check: verify model_id exists in /v1/models and voice_id exists in /v1/voices/{voice_id}."""
        self.validate_configuration()
        headers = {"xi-api-key": self.api_key, "Accept": "application/json"}
        owns_client = client is None
        http_client = client or self._build_client()
        try:
            models_resp = http_client.get(f"{self.base_url}/v1/models", headers=headers)
            self._raise_for_status(models_resp)
            models_payload = models_resp.json()
            model_ids = [
                m.get("model_id")
                for m in (models_payload if isinstance(models_payload, list) else models_payload.get("models", []))
                if isinstance(m, dict)
            ]
            if self.model_id not in model_ids:
                raise ElevenLabsTTSError(
                    "config",
                    None,
                    f"ElevenLabs model_id={self.model_id!r} not found in /v1/models",
                )

            voice_resp = http_client.get(
                f"{self.base_url}/v1/voices/{self.voice_id}",
                headers=headers,
            )
            self._raise_for_status(voice_resp)
            return {
                "ok": True,
                "model_id": self.model_id,
                "voice_id_configured": True,
                "output_format": self.output_format,
            }
        except ElevenLabsTTSError:
            raise
        except httpx.TimeoutException as exc:
            raise ElevenLabsTTSError("timeout", None, "ElevenLabs verification timed out") from exc
        except httpx.HTTPError as exc:
            raise ElevenLabsTTSError("network", None, f"ElevenLabs verification network error: {type(exc).__name__}") from exc
        finally:
            if owns_client:
                http_client.close()

    def _new_encoder_for_params(self, sample_rate: int, is_opus: bool):
        if is_opus:
            return opus_encoder_utils.OpusEncoderUtils(
                sample_rate=sample_rate, channels=1, frame_size_ms=60
            )
        return pcm_encoder_utils.PcmFrameEncoder(
            sample_rate=sample_rate, channels=1, frame_size_ms=60
        )

    def dry_run_synthetic_pcm(
        self,
        pcm_chunks: Optional[list[bytes]] = None,
        target_sample_rate: int = 24000,
        is_opus: bool = True,
    ) -> list[bytes]:
        """Exercise odd-byte chunk carryover and Opus/PCM encoding without network calls or quota."""
        src_rate = self.parse_output_format_sample_rate()
        if pcm_chunks is None:
            # 180ms synthetic sine wave split across odd chunk boundaries
            t = np.arange(int(src_rate * 0.18), dtype=np.float64) / float(src_rate)
            samples = (np.sin(2.0 * np.pi * 440.0 * t) * 6000.0).astype(np.int16).tobytes()
            pcm_chunks = [samples[:1333], samples[1333:4100], samples[4100:]]

        frames: list[bytes] = []
        encoder = self._new_encoder_for_params(target_sample_rate, is_opus)
        odd_byte = b""
        try:
            for chunk in pcm_chunks:
                if not chunk:
                    continue
                pcm = odd_byte + chunk
                if len(pcm) % 2 == 1:
                    odd_byte = pcm[-1:]
                    pcm = pcm[:-1]
                else:
                    odd_byte = b""
                if not pcm:
                    continue
                if src_rate != target_sample_rate:
                    pcm = _resample_s16le(pcm, src_rate, target_sample_rate)
                encoder.encode_pcm_to_opus_stream(pcm, end_of_stream=False, callback=frames.append)
            encoder.encode_pcm_to_opus_stream(b"", end_of_stream=True, callback=frames.append)
            return frames
        finally:
            encoder.close()

    def _raise_for_status(self, response: httpx.Response) -> None:
        status = response.status_code
        if status == 200:
            return
        if status in (401, 403):
            raise ElevenLabsTTSError("auth", status, f"ElevenLabs authentication failed (HTTP {status})")
        if status == 429:
            raise ElevenLabsTTSError("rate_limit", status, "ElevenLabs rate limited (HTTP 429)")
        raise ElevenLabsTTSError("http_error", status, f"ElevenLabs HTTP error {status}")

    def cancel_active_turn(self, sentence_id: Optional[str] = None) -> None:
        """Immediately signal and close any in-flight ElevenLabs streaming HTTP request."""
        with self._turn_lock:
            if sentence_id is not None and self._active_turn_id != sentence_id:
                return
            cancel_ev = self._active_cancel_event
            resp = self._active_response
        if cancel_ev is not None:
            cancel_ev.set()
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass

    def _turn_cancelled(
        self,
        sentence_id: Optional[str],
        cancel_event: Optional[threading.Event],
    ) -> bool:
        if cancel_event is not None and cancel_event.is_set():
            return True
        if self.conn is not None:
            if getattr(self.conn, "stop_event", None) is not None and self.conn.stop_event.is_set():
                return True
            if sentence_id is not None and not self.is_turn_active(sentence_id):
                return True
        return False

    def stream_pcm_to_frames(
        self,
        text: str,
        on_frame: Callable[[bytes], None],
        sentence_id: Optional[str] = None,
        on_first_frame: Optional[Callable[[], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        target_sample_rate: Optional[int] = None,
        is_opus: Optional[bool] = None,
    ) -> int:
        """Stream ElevenLabs `pcm_*` response and emit Opus/PCM frames cleanly."""
        self.validate_configuration()
        cleaned = clean_tts_text(
            text,
            correct_words_pattern=self._correct_words_pattern,
            correct_words=self.correct_words,
        )
        if not cleaned:
            return 0

        src_rate = self.parse_output_format_sample_rate()
        dst_rate = int(target_sample_rate or (getattr(self.conn, "sample_rate", None) or src_rate))
        use_opus = self.output_is_opus() if is_opus is None else bool(is_opus)

        turn_cancel = cancel_event or threading.Event()
        if self._turn_cancelled(sentence_id, turn_cancel):
            return 0

        # Cancel any stale in-flight stream before opening a new one.
        with self._turn_lock:
            prev_cancel = self._active_cancel_event
            prev_resp = self._active_response
            self._active_cancel_event = turn_cancel
            self._active_response = None
            self._active_turn_id = sentence_id
        if prev_cancel is not None and prev_cancel is not turn_cancel:
            prev_cancel.set()
        if prev_resp is not None:
            try:
                prev_resp.close()
            except Exception:
                pass

        payload = {
            "text": cleaned,
            "model_id": self.model_id,
        }
        if self.language_code:
            payload["language_code"] = self.language_code
        if self.voice_settings:
            payload["voice_settings"] = self.voice_settings
        if self.apply_text_normalization:
            payload["apply_text_normalization"] = self.apply_text_normalization

        params = {"output_format": self.output_format}
        if self.optimize_streaming_latency is not None:
            params["optimize_streaming_latency"] = str(self.optimize_streaming_latency)

        url = f"{self.base_url}/v1/text-to-speech/{self.voice_id}/stream"
        encoder = self._new_encoder_for_params(dst_rate, use_opus)
        odd_byte = b""
        frames_emitted = 0
        first_emitted = False
        started_at = time.monotonic()

        def emit_frame(encoded_bytes: bytes) -> None:
            nonlocal frames_emitted, first_emitted
            if not encoded_bytes or self._turn_cancelled(sentence_id, turn_cancel):
                return
            if not first_emitted:
                first_emitted = True
                if on_first_frame is not None:
                    on_first_frame()
            on_frame(encoded_bytes)
            frames_emitted += 1

        client, owns_client = self._acquire_shared_client()
        try:
            with client.stream(
                "POST",
                url,
                params=params,
                headers=self._build_headers(),
                json=payload,
            ) as resp:
                with self._turn_lock:
                    if self._active_cancel_event is turn_cancel:
                        self._active_response = resp

                if self._turn_cancelled(sentence_id, turn_cancel):
                    return frames_emitted

                if resp.status_code != 200:
                    self._raise_for_status(resp)

                for chunk in resp.iter_bytes(chunk_size=2880):
                    if self._turn_cancelled(sentence_id, turn_cancel):
                        return frames_emitted
                    if not chunk:
                        continue
                    pcm = odd_byte + chunk
                    if len(pcm) % 2 == 1:
                        odd_byte = pcm[-1:]
                        pcm = pcm[:-1]
                    else:
                        odd_byte = b""
                    if not pcm:
                        continue
                    if src_rate != dst_rate:
                        pcm = _resample_s16le(pcm, src_rate, dst_rate)
                    encoder.encode_pcm_to_opus_stream(
                        pcm, end_of_stream=False, callback=emit_frame
                    )

            if self._turn_cancelled(sentence_id, turn_cancel):
                return frames_emitted

            encoder.encode_pcm_to_opus_stream(b"", end_of_stream=True, callback=emit_frame)
            if frames_emitted == 0:
                raise ElevenLabsTTSError(
                    "empty_audio", 200, "ElevenLabs returned no playable PCM frames"
                )

            elapsed_ms = int((time.monotonic() - started_at) * 1000)
            logger.bind(tag=TAG).info(
                f"ElevenLabs v4 synthesized frames={frames_emitted} elapsed_ms={elapsed_ms} text_len={len(cleaned)}"
            )
            return frames_emitted
        except ElevenLabsTTSError:
            raise
        except httpx.TimeoutException as exc:
            if not owns_client:
                self._reset_shared_client()
            raise ElevenLabsTTSError("timeout", None, "ElevenLabs TTS request timed out") from exc
        except httpx.HTTPError as exc:
            if not owns_client:
                self._reset_shared_client()
            if self._turn_cancelled(sentence_id, turn_cancel):
                return frames_emitted
            raise ElevenLabsTTSError(
                "network", None, f"ElevenLabs TTS network error: {type(exc).__name__}"
            ) from exc
        except Exception as exc:
            if not owns_client:
                self._reset_shared_client()
            if self._turn_cancelled(sentence_id, turn_cancel):
                return frames_emitted
            raise ElevenLabsTTSError(
                "network", None, f"ElevenLabs TTS unexpected error: {type(exc).__name__}"
            ) from exc
        finally:
            if owns_client:
                try:
                    client.close()
                except Exception:
                    pass
            with self._turn_lock:
                if self._active_cancel_event is turn_cancel:
                    self._active_cancel_event = None
                    self._active_response = None
                    self._active_turn_id = None
            encoder.close()

    def tts_text_priority_thread(self):
        """Stream queued TTS segments using per-turn encoders and delayed first-frame activation."""
        while not self.conn.stop_event.is_set():
            try:
                message = self.tts_text_queue.get(timeout=1)
                if self.conn.client_abort:
                    continue
                if message.sentence_id != self.conn.sentence_id:
                    continue
                turn_id = message.sentence_id
                self.current_sentence_id = turn_id

                if message.sentence_type == SentenceType.FIRST:
                    self.processed_chars = 0
                    self.tts_text_buff = []
                    self.before_stop_play_files.clear()
                elif ContentType.TEXT == message.content_type:
                    if message.content_detail:
                        self.tts_text_buff.append(message.content_detail)
                elif ContentType.FILE == message.content_type:
                    if message.content_file and os.path.exists(message.content_file):
                        self._process_audio_file_stream(
                            message.content_file,
                            callback=self.opus_handler_for_sentence(turn_id),
                        )

                if message.sentence_type == SentenceType.LAST:
                    full_text = "".join(self.tts_text_buff)
                    if full_text.strip() and self.is_turn_active(turn_id):
                        first_announced = False

                        def on_first():
                            nonlocal first_announced
                            if not first_announced and self.is_turn_active(turn_id):
                                first_announced = True
                                self.tts_audio_queue.put(
                                    (SentenceType.FIRST, [], full_text, turn_id)
                                )

                        try:
                            self.stream_pcm_to_frames(
                                full_text,
                                on_frame=self.opus_handler_for_sentence(turn_id),
                                sentence_id=turn_id,
                                on_first_frame=on_first,
                            )
                        except ElevenLabsTTSError as err:
                            logger.bind(tag=TAG).error(
                                f"ElevenLabs v4 stream failed: category={err.category} status={err.status_code}"
                            )
                    self._process_before_stop_play_files(turn_id)

            except queue.Empty:
                continue
            except Exception as exc:
                logger.bind(tag=TAG).error(
                    f"处理 ElevenLabs TTS 文本失败: {exc}\n{traceback.format_exc()}"
                )

    def to_tts(self, text: str) -> list:
        """Synthesize `text` synchronously and return Opus/PCM frames."""
        frames: list[bytes] = []
        try:
            self.stream_pcm_to_frames(text, on_frame=frames.append)
            return frames
        except ElevenLabsTTSError as err:
            logger.bind(tag=TAG).error(
                f"ElevenLabs v4 to_tts failed: category={err.category} status={err.status_code}"
            )
            return []

    async def text_to_speak(self, text, output_file):
        """Implement TTSProviderBase abstract contract (returns raw PCM bytes or writes WAV file)."""
        self.validate_configuration()
        cleaned = clean_tts_text(
            text,
            correct_words_pattern=self._correct_words_pattern,
            correct_words=self.correct_words,
        )
        if not cleaned:
            return b""
        sample_rate = self.parse_output_format_sample_rate()
        payload = {"text": cleaned, "model_id": self.model_id}
        if self.language_code:
            payload["language_code"] = self.language_code
        if self.voice_settings:
            payload["voice_settings"] = self.voice_settings

        def _fetch_pcm() -> bytes:
            with self._build_client() as client:
                resp = client.post(
                    f"{self.base_url}/v1/text-to-speech/{self.voice_id}/stream",
                    params={"output_format": self.output_format},
                    headers=self._build_headers(),
                    json=payload,
                )
                self._raise_for_status(resp)
                pcm = resp.content
                if len(pcm) % 2 == 1:
                    pcm = pcm[:-1]
                return pcm

        pcm_bytes = await asyncio.to_thread(_fetch_pcm)
        if not pcm_bytes:
            raise ElevenLabsTTSError("empty_audio", 200, "ElevenLabs returned empty PCM")
        if output_file:
            with wave.open(output_file, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(pcm_bytes)
            return output_file
        return pcm_bytes

    async def close(self):
        self.cancel_active_turn()
        self._reset_shared_client()
        await super().close()
