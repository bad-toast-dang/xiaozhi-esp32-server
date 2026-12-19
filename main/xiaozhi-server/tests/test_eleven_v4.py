import os
import sys
import threading
import unittest
from pathlib import Path

import httpx
import numpy as np

SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

import _test_bootstrap  # noqa: E402,F401
from core.providers.tts.eleven_v4 import (  # noqa: E402
    ElevenLabsTTSError,
    TTSProvider,
    clean_tts_text,
)


def _make_sine_pcm(duration_s: float = 0.24, sample_rate: int = 24000, freq: float = 440.0) -> bytes:
    t = np.arange(int(sample_rate * duration_s), dtype=np.float64) / float(sample_rate)
    return (np.sin(2.0 * np.pi * freq * t) * 5000.0).astype(np.int16).tobytes()


class ElevenV4ProviderTests(unittest.TestCase):
    def _provider(self, transport=None, **overrides):
        def factory():
            return httpx.Client(transport=transport)

        cfg = {
            "api_key": "sk-test-secret-key-do-not-log",
            "voice_id": "voice-gulan-test",
            "model_id": "eleven_v4",
            "language_code": "zh",
            "output_format": "pcm_24000",
            "base_url": "https://api.elevenlabs.test",
            "http_client_factory": factory if transport is not None else None,
        }
        cfg.update(overrides)
        return TTSProvider(cfg, delete_audio_file=True)

    def test_clean_tts_text_strips_markdown_urls_html_and_emoji(self):
        raw = "**顾岚**：查看 [日程表](https://example.com/cal?token=abc) <b>重要</b> https://foo.bar/x 😊\n\n记得喝水。"
        cleaned = clean_tts_text(raw)
        self.assertEqual(cleaned, "顾岚：查看 日程表 重要 记得喝水。")
        self.assertNotIn("https://", cleaned)
        self.assertNotIn("<b>", cleaned)
        self.assertNotIn("😊", cleaned)

    def test_validate_rejects_placeholders_and_invalid_format(self):
        with self.assertRaises(ElevenLabsTTSError) as ctx1:
            self._provider(api_key="${ELEVENLABS_API_KEY}").validate_configuration()
        self.assertEqual(ctx1.exception.category, "config")

        with self.assertRaises(ElevenLabsTTSError) as ctx2:
            self._provider(output_format="mp3_44100_128").validate_configuration()
        self.assertEqual(ctx2.exception.category, "config")

    def test_verify_remote_resources_checks_model_and_voice(self):
        seen_headers = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_headers.append(dict(request.headers))
            if request.url.path == "/v1/models":
                return httpx.Response(200, json=[{"model_id": "eleven_v4"}])
            if request.url.path == "/v1/voices/voice-gulan-test":
                return httpx.Response(200, json={"voice_id": "voice-gulan-test"})
            return httpx.Response(404)

        provider = self._provider(transport=httpx.MockTransport(handler))
        res = provider.verify_remote_resources()
        self.assertTrue(res["ok"])
        self.assertEqual(res["model_id"], "eleven_v4")
        self.assertEqual(seen_headers[0]["xi-api-key"], "sk-test-secret-key-do-not-log")

        def missing_model_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=[{"model_id": "eleven_flash_v2_5"}])

        bad_provider = self._provider(transport=httpx.MockTransport(missing_model_handler))
        with self.assertRaises(ElevenLabsTTSError) as err:
            bad_provider.verify_remote_resources()
        self.assertEqual(err.exception.category, "config")

    def test_dry_run_synthetic_pcm_handles_odd_chunks(self):
        provider = self._provider()
        pcm = _make_sine_pcm(duration_s=0.18, sample_rate=24000)
        chunks = [pcm[:777], pcm[777:3332], pcm[3332:]]  # includes odd chunk boundary
        opus_frames = provider.dry_run_synthetic_pcm(chunks, target_sample_rate=24000, is_opus=True)
        self.assertGreaterEqual(len(opus_frames), 3)
        self.assertTrue(all(isinstance(f, bytes) and len(f) > 0 for f in opus_frames))

        pcm_frames = provider.dry_run_synthetic_pcm(chunks, target_sample_rate=24000, is_opus=False)
        self.assertEqual(len(pcm_frames), 3)
        self.assertTrue(all(len(f) == 2880 for f in pcm_frames))

    def test_stream_pcm_to_frames_odd_chunks_payload_and_first_frame_callback(self):
        pcm = _make_sine_pcm(duration_s=0.24, sample_rate=24000)
        odd_chunks = [pcm[:511], pcm[511:1800], pcm[1800:5555], pcm[5555:]]
        captured_requests = []

        class ChunkedStream(httpx.SyncByteStream):
            def __iter__(self):
                for part in odd_chunks:
                    yield part

        def handler(request: httpx.Request) -> httpx.Response:
            captured_requests.append(request)
            return httpx.Response(200, stream=ChunkedStream())

        provider = self._provider(transport=httpx.MockTransport(handler))
        events = []
        frames = []

        count = provider.stream_pcm_to_frames(
            "**晚上好**，已帮你记下这件事。",
            on_frame=lambda f: (events.append("frame"), frames.append(f)),
            on_first_frame=lambda: events.append("first"),
            target_sample_rate=24000,
            is_opus=True,
        )

        self.assertEqual(count, 4)  # 240ms / 60ms = 4 Opus frames
        self.assertEqual(len(frames), 4)
        self.assertEqual(events[0], "first")
        self.assertEqual(events[1:], ["frame", "frame", "frame", "frame"])

        req = captured_requests[0]
        self.assertEqual(req.url.path, "/v1/text-to-speech/voice-gulan-test/stream")
        self.assertEqual(req.url.params.get("output_format"), "pcm_24000")
        self.assertEqual(req.headers.get("xi-api-key"), "sk-test-secret-key-do-not-log")
        body = req.content.decode("utf-8")
        self.assertIn('"model_id":"eleven_v4"', body.replace(" ", ""))
        self.assertIn('"language_code":"zh"', body.replace(" ", ""))

    def test_stream_resamples_when_target_rate_differs(self):
        pcm = _make_sine_pcm(duration_s=0.12, sample_rate=24000)

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=pcm)

        provider = self._provider(transport=httpx.MockTransport(handler))
        frames = []
        count = provider.stream_pcm_to_frames(
            "测试重采样",
            on_frame=frames.append,
            target_sample_rate=16000,
            is_opus=False,
        )
        self.assertEqual(count, 2)  # 120ms / 60ms at 16kHz -> 2 frames of 1920 bytes
        self.assertTrue(all(len(f) == 1920 for f in frames))

    def test_error_classification_and_secret_redaction(self):
        for status, expected_cat in [(401, "auth"), (429, "rate_limit"), (500, "http_error")]:
            def handler(_req: httpx.Request, code=status) -> httpx.Response:
                return httpx.Response(code, text="error")

            provider = self._provider(transport=httpx.MockTransport(handler))
            with self.assertRaises(ElevenLabsTTSError) as ctx:
                provider.stream_pcm_to_frames("你好", on_frame=lambda _f: None)
            self.assertEqual(ctx.exception.category, expected_cat)
            self.assertEqual(ctx.exception.status_code, status)
            self.assertNotIn("sk-test-secret-key-do-not-log", str(ctx.exception))

        def empty_handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=b"")

        empty_provider = self._provider(transport=httpx.MockTransport(empty_handler))
        with self.assertRaises(ElevenLabsTTSError) as empty_ctx:
            empty_provider.stream_pcm_to_frames("你好", on_frame=lambda _f: None)
        self.assertEqual(empty_ctx.exception.category, "empty_audio")

        def timeout_handler(_req: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out")

        timeout_provider = self._provider(transport=httpx.MockTransport(timeout_handler))
        with self.assertRaises(ElevenLabsTTSError) as to_ctx:
            timeout_provider.stream_pcm_to_frames("你好", on_frame=lambda _f: None)
        self.assertEqual(to_ctx.exception.category, "timeout")

    def test_cancel_mid_stream_aborts_cleanly(self):
        pcm_frame = _make_sine_pcm(duration_s=0.06, sample_rate=24000)
        cancel_ev = threading.Event()
        yielded = 0

        class SlowStream(httpx.SyncByteStream):
            def __iter__(self):
                nonlocal yielded
                for _ in range(10):
                    yielded += 1
                    yield pcm_frame

        def handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=SlowStream())

        provider = self._provider(transport=httpx.MockTransport(handler))
        frames = []

        def on_frame(f):
            frames.append(f)
            cancel_ev.set()

        count = provider.stream_pcm_to_frames(
            "长句子取消测试",
            on_frame=on_frame,
            cancel_event=cancel_ev,
            is_opus=False,
        )
        self.assertEqual(count, 1)
        self.assertLess(yielded, 10)


if __name__ == "__main__":
    unittest.main()
