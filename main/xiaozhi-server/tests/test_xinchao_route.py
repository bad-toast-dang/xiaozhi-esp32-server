import asyncio
import json
import os
import queue
import sys
import threading
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx

SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

import _test_bootstrap  # noqa: E402,F401
from config.logger import logger as loguru_logger  # noqa: E402
from core.handle.abortHandle import handleAbortMessage  # noqa: E402
from core.handle.receiveAudioHandle import no_voice_close_connect, startToChat  # noqa: E402
from core.handle.textHandler.listenMessageHandler import ListenTextMessageHandler  # noqa: E402
from core.handle.xinchaoRoute import (  # noqa: E402
    get_or_rotate_session_id,
    reset_xinchao_session,
    strip_leading_wake_word,
)
from core.providers.tts.dto.dto import SentenceType  # noqa: E402
from core.providers.tts.eleven_v4 import TTSProvider as ElevenV4Provider  # noqa: E402


class FakeWebSocket:
    def __init__(self):
        self.sent = []
        self.closed = False

    async def send(self, data):
        self.sent.append(data)

    async def close(self):
        self.closed = True

    def json_messages(self):
        out = []
        for item in self.sent:
            if isinstance(item, str):
                out.append(json.loads(item))
        return out


def _make_conn(bridge_handler, tts_transport=None, bridge_token="bridge-secret-token-0123456789"):
    def async_client_factory():
        return httpx.AsyncClient(transport=httpx.MockTransport(bridge_handler))

    def sync_client_factory():
        return httpx.Client(transport=httpx.MockTransport(tts_transport))

    tts_cfg = {
        "api_key": "sk-test-eleven-secret",
        "voice_id": "voice-gulan",
        "model_id": "eleven_v4",
        "language_code": "zh",
        "output_format": "pcm_24000",
        "base_url": "https://api.elevenlabs.test",
        "http_client_factory": sync_client_factory if tts_transport else None,
    }
    tts = ElevenV4Provider(tts_cfg, delete_audio_file=True)

    conn = SimpleNamespace()
    conn.config = {
        "xinchao": {
            "enabled": True,
            "bridge_url": "http://127.0.0.1:18120/v1/turns",
            "bridge_token": bridge_token,
            "timeout_seconds": 5.0,
            "idle_reset_seconds": 120.0,
            "wake_words": ["你好顾岚"],
            "http_client_factory": async_client_factory,
        },
        "wakeup_words": ["你好顾岚"],
        "exit_commands": ["退出", "关闭"],
        "close_connection_no_voice_time": 120,
    }
    conn.session_id = str(uuid.uuid4())
    conn.device_id = "aa:bb:cc:dd:ee:ff"
    conn.headers = {"device-id": conn.device_id}
    conn.websocket = FakeWebSocket()
    conn.logger = loguru_logger
    conn.need_bind = False
    conn.read_config_from_api = False
    conn.report_asr_enable = False
    conn.report_tts_enable = False
    conn.client_abort = False
    conn.client_is_speaking = False
    conn.client_listen_mode = "auto"
    conn.client_have_voice = False
    conn.client_voice_stop = False
    conn.close_after_chat = False
    conn.sentence_id = None
    conn.audio_format = "opus"
    conn.sample_rate = 24000
    conn.max_output_size = 0
    conn.introduced_speakers = set()
    conn.current_speaker = None
    conn.cmd_exit = ["退出", "关闭"]
    conn.intent_type = "nointent"
    conn.last_activity_time = 0.0
    conn.stop_event = threading.Event()
    conn.audio_flow_control = {}
    conn.audio_rate_controller = None
    conn.tts = tts
    tts.conn = conn
    conn.asr_audio = []
    conn.report_queue = queue.Queue()
    conn.chat_called = False
    conn.closed_called = False

    def clear_queues():
        while not tts.tts_audio_queue.empty():
            tts.tts_audio_queue.get_nowait()

    def clearSpeakStatus():
        conn.client_is_speaking = False

    def reset_audio_states():
        conn.client_have_voice = False
        conn.client_voice_stop = False
        conn.asr_audio = []

    async def close():
        conn.closed_called = True
        conn.stop_event.set()
        await tts.close()

    def chat(*args, **kwargs):
        conn.chat_called = True
        raise AssertionError("conn.chat must never be called under xinchao route")

    conn.clear_queues = clear_queues
    conn.clearSpeakStatus = clearSpeakStatus
    conn.reset_audio_states = reset_audio_states
    conn.close = close
    conn.chat = chat
    return conn


class XinchaoRouteTests(unittest.TestCase):
    def test_strip_leading_wake_word(self):
        self.assertEqual(strip_leading_wake_word("你好顾岚"), (True, ""))
        self.assertEqual(strip_leading_wake_word("你好，顾岚！"), (True, ""))
        self.assertEqual(strip_leading_wake_word("你好顾岚，记住我周五去杭州"), (True, "记住我周五去杭州"))
        self.assertEqual(strip_leading_wake_word("你好顾岚帮我关台灯"), (True, "帮我关台灯"))
        self.assertEqual(strip_leading_wake_word("今天天气如何"), (False, "今天天气如何"))

    def test_session_rotation_on_wake_and_idle_timeout(self):
        conn = _make_conn(lambda req: httpx.Response(200, json={"turn_id": "x", "kind": "chat", "text": "ok"}))
        s1 = get_or_rotate_session_id(conn)
        s2 = get_or_rotate_session_id(conn)
        self.assertEqual(s1, s2)
        uuid.UUID(s1, version=4)

        # Simulate > 120s idle
        conn._xinchao_state.last_activity_monotonic -= 130.0
        s3 = get_or_rotate_session_id(conn)
        self.assertNotEqual(s3, s1)

        s4 = reset_xinchao_session(conn, reason="wake")
        self.assertNotEqual(s4, s3)

    def test_wake_only_detect_plays_ready_cue_without_calling_bridge(self):
        bridge_calls = []

        def bridge_handler(req: httpx.Request) -> httpx.Response:
            bridge_calls.append(req)
            return httpx.Response(200, json={"turn_id": "t", "kind": "chat", "text": "hi"})

        async def scenario():
            conn = _make_conn(bridge_handler)
            handler = ListenTextMessageHandler()
            await handler.handle(conn, {"type": "listen", "state": "detect", "text": "你好顾岚"})
            self.assertEqual(bridge_calls, [])
            self.assertFalse(conn.chat_called)

            msgs = conn.websocket.json_messages()
            self.assertTrue(any(m.get("type") == "tts" and m.get("state") == "start" for m in msgs))

            items = []
            while not conn.tts.tts_audio_queue.empty():
                items.append(conn.tts.tts_audio_queue.get_nowait())
            self.assertEqual(items[0][0], SentenceType.FIRST)
            self.assertGreater(sum(1 for i in items if i[0] == SentenceType.MIDDLE), 0)
            self.assertEqual(items[-1][0], SentenceType.LAST)

        asyncio.run(scenario())

    def test_turn_executes_bridge_delays_tts_start_and_redacts_logs(self):
        pcm_24k = b"\x10\x05" * 1440 * 2  # 120ms of mono S16LE
        bridge_requests = []

        def bridge_handler(req: httpx.Request) -> httpx.Response:
            bridge_requests.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "turn_id": bridge_requests[-1]["turn_id"],
                    "kind": "memory_saved",
                    "text": "好，我记住你喜欢喝美式不加糖。",
                },
            )

        def tts_handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=pcm_24k)

        log_records = []
        sink_id = loguru_logger.add(lambda m: log_records.append(str(m)), level="DEBUG")

        async def scenario():
            conn = _make_conn(
                bridge_handler,
                tts_transport=tts_handler,
                bridge_token="super-secret-bridge-token-9999",
            )
            secret_prompt = "你好顾岚，记住我最爱喝冰美式不要糖"
            await startToChat(conn, json.dumps({"content": secret_prompt, "speaker": "Master"}, ensure_ascii=False))
            task = conn._xinchao_state.active_task
            self.assertIsNotNone(task)
            await task

            self.assertFalse(conn.chat_called)
            self.assertEqual(len(bridge_requests), 1)
            self.assertEqual(bridge_requests[0]["text"], "记住我最爱喝冰美式不要糖")
            uuid.UUID(bridge_requests[0]["session_id"], version=4)
            uuid.UUID(bridge_requests[0]["turn_id"], version=4)

            ws_msgs = conn.websocket.json_messages()
            # Order check: stt -> llm(thinking) -> llm(memory_saved) -> tts(start)
            types_states = [(m.get("type"), m.get("state") or m.get("kind")) for m in ws_msgs]
            self.assertEqual(
                types_states,
                [
                    ("stt", None),
                    ("llm", "thinking"),
                    ("llm", "memory_saved"),
                    ("tts", "start"),
                ],
            )

            queued = []
            while not conn.tts.tts_audio_queue.empty():
                queued.append(conn.tts.tts_audio_queue.get_nowait())
            self.assertEqual(queued[0][0], SentenceType.FIRST)
            self.assertEqual(queued[-1][0], SentenceType.LAST)
            middle_frames = [q[1] for q in queued if q[0] == SentenceType.MIDDLE]
            self.assertEqual(len(middle_frames), 2)

        try:
            asyncio.run(scenario())
        finally:
            loguru_logger.remove(sink_id)

        joined_logs = "\n".join(log_records)
        self.assertNotIn("冰美式", joined_logs)
        self.assertNotIn("美式不加糖", joined_logs)
        self.assertNotIn("super-secret-bridge-token", joined_logs)
        self.assertNotIn("sk-test-eleven-secret", joined_logs)

    def test_tts_401_restores_idle_with_unavailable_kind(self):
        def bridge_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            return httpx.Response(200, json={"turn_id": body["turn_id"], "kind": "chat", "text": "你好呀"})

        def tts_401(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(401, text="invalid key")

        async def scenario():
            conn = _make_conn(bridge_handler, tts_transport=tts_401)
            await startToChat(conn, "今晚吃什么")
            await conn._xinchao_state.active_task

            msgs = conn.websocket.json_messages()
            states = [(m.get("type"), m.get("state") or m.get("kind")) for m in msgs]
            self.assertIn(("llm", "unavailable"), states)
            self.assertEqual(states[-2:], [("tts", "start"), ("tts", "stop")])
            self.assertFalse(conn.client_is_speaking)

        asyncio.run(scenario())

    def test_barge_in_abort_cancels_inflight_bridge_turn(self):
        started = asyncio.Event()

        async def bridge_slow(req: httpx.Request) -> httpx.Response:
            started.set()
            await asyncio.sleep(5.0)
            return httpx.Response(200, json={"turn_id": "x", "kind": "chat", "text": "late"})

        async def scenario():
            conn = _make_conn(bridge_slow)
            await startToChat(conn, "慢请求打断测试")
            await started.wait()
            task = conn._xinchao_state.active_task
            await handleAbortMessage(conn, from_device=True)
            with self.assertRaises(asyncio.CancelledError):
                await task
            msgs = conn.websocket.json_messages()
            self.assertEqual(msgs[-1], {"type": "tts", "state": "stop", "session_id": conn.session_id})
            self.assertFalse(conn.client_is_speaking)

        asyncio.run(scenario())

    def test_no_voice_idle_timeout_closes_without_farewell_prompt(self):
        called = []

        def bridge_handler(req: httpx.Request) -> httpx.Response:
            called.append(req)
            return httpx.Response(200, json={"turn_id": "x", "kind": "chat", "text": "ok"})

        async def scenario():
            conn = _make_conn(bridge_handler)
            conn.last_activity_time = 1.0  # long in past
            await no_voice_close_connect(conn, have_voice=False)
            self.assertTrue(conn.closed_called)
            self.assertEqual(called, [])

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()
