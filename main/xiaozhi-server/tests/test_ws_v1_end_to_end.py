import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import websockets

SERVER_ROOT = Path(__file__).resolve().parents[1]
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

import _test_bootstrap  # noqa: E402,F401
from core.handle.receiveAudioHandle import startToChat  # noqa: E402
from core.websocket_server import WebSocketServer  # noqa: E402

NODE_EXE = Path(r"D:\tools\node-extract\PFiles64\nodejs\node.exe")
BRIDGE_SCRIPT = Path(r"D:\p\xinchao-nian\platform\stackchan-bridge.mjs")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_sine_pcm(duration_s: float = 0.24, sample_rate: int = 24000, freq: float = 520.0) -> bytes:
    t = np.arange(int(sample_rate * duration_s), dtype=np.float64) / float(sample_rate)
    return (np.sin(2.0 * np.pi * freq * t) * 5500.0).astype(np.int16).tobytes()


class _MockBackendState:
    def __init__(self):
        self.slow_mode = threading.Event()
        self.gateway_calls = []
        self.tts_calls = []
        self.xinchao_calls = []


def _start_mock_backend(state: _MockBackendState):
    pcm_payload = _make_sine_pcm(duration_s=0.24, sample_rate=24000)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(length).decode("utf-8") if length else "{}"

            if self.path.startswith("/stackchan/"):
                state.gateway_calls.append((self.path, json.loads(body)))
                if state.slow_mode.is_set():
                    time.sleep(2.5)
                resp = {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "今晚月色很温柔，我一直陪着你呢。",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                }
                raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if self.path.startswith("/v1/text-to-speech/"):
                state.tts_calls.append((self.path, json.loads(body)))
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(pcm_payload)))
                self.end_headers()
                # Split intentionally across odd-byte boundary
                split_pt = 1555
                self.wfile.write(pcm_payload[:split_pt])
                self.wfile.flush()
                self.wfile.write(pcm_payload[split_pt:])
                self.wfile.flush()
                return

            if self.path == "/v1/hook-recall":
                state.xinchao_calls.append(self.path)
                raw = json.dumps({"matches": []}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if self.path == "/v1/trace":
                state.xinchao_calls.append(self.path)
                raw = json.dumps(
                    {"ok": True, "bucket_id": "dynamic", "digest": "a" * 64, "version": 1}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


class _StubVAD:
    def is_vad(self, _conn, _frame):
        return False


class _StubASR:
    from core.providers.asr.dto.dto import InterfaceType

    interface_type = InterfaceType.LOCAL

    async def open_audio_channels(self, _conn):
        return None

    async def close(self):
        return None


class WebSocketEndToEndTests(unittest.TestCase):
    @unittest.skipUnless(NODE_EXE.is_file() and BRIDGE_SCRIPT.is_file(), "Node or stackchan-bridge.mjs not present")
    def test_ws_v1_end_to_end_with_real_node_bridge(self):
        backend_state = _MockBackendState()
        mock_backend = _start_mock_backend(backend_state)
        backend_port = mock_backend.server_address[1]
        bridge_port = _free_port()
        bridge_token = "e2e-bridge-token-0123456789abcdef"

        tmp_dir = Path(tempfile.mkdtemp(prefix="xz_e2e_"))
        prompt_file = tmp_dir / "gulan.txt"
        prompt_file.write_text("你是顾岚，温和陪伴的桌面伙伴。", encoding="utf-8")
        ledger_file = tmp_dir / "ledger.json"

        env = os.environ.copy()
        env.update(
            {
                "STACKCHAN_BRIDGE_HOST": "127.0.0.1",
                "STACKCHAN_BRIDGE_PORT": str(bridge_port),
                "STACKCHAN_BRIDGE_TOKEN": bridge_token,
                "STACKCHAN_GATEWAY_TOKEN": "gw-secret-token",
                "OH2P_VOICE_GATEWAY_URL": f"http://127.0.0.1:{backend_port}",
                "OH2P_VOICE_PROVIDER": "gemini",
                "OH2P_VOICE_MODEL": "gemini-2.5-flash",
                "OH2P_VOICE_PROMPT_FILE": str(prompt_file),
                "OH2P_VOICE_API_KEY": "fake-gemini-key",
                "OH2P_MIJIA_POWER": "false",
                "STACKCHAN_LEDGER_PATH": str(ledger_file),
            }
        )
        bridge_proc = subprocess.Popen(
            [str(NODE_EXE), str(BRIDGE_SCRIPT)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            ready_line = bridge_proc.stdout.readline()
            self.assertIn("stackchan_bridge_listening", ready_line)

            active_handlers = []

            async def run_ws_flow():
                tmp_log_dir = tmp_dir / "logs"
                tmp_log_dir.mkdir(parents=True, exist_ok=True)
                config = {
                    "server": {
                        "ip": "127.0.0.1",
                        "port": 0,
                        "auth_key": "test-auth-key",
                        "auth": {"enabled": False, "allowed_devices": []},
                    },
                    "log": {
                        "log_level": "INFO",
                        "log_dir": str(tmp_log_dir),
                        "log_file": "e2e.log",
                        "data_dir": str(tmp_dir),
                    },
                    "delete_audio": True,
                    "close_connection_no_voice_time": 120,
                    "tts_timeout": 10,
                    "tts_audio_send_delay": 0,
                    "enable_wakeup_words_response_cache": False,
                    "enable_greeting": True,
                    "exit_commands": ["退出", "关闭"],
                    "wakeup_words": ["你好顾岚"],
                    "xiaozhi": {
                        "type": "hello",
                        "version": 1,
                        "transport": "websocket",
                        "audio_params": {
                            "format": "opus",
                            "sample_rate": 24000,
                            "channels": 1,
                            "frame_duration": 60,
                        },
                    },
                    "selected_module": {
                        "TTS": "ElevenV4TTS",
                        "Memory": "nomem",
                        "Intent": "nointent",
                    },
                    "TTS": {
                        "ElevenV4TTS": {
                            "type": "eleven_v4",
                            "api_key": "sk-e2e-secret",
                            "voice_id": "voice-gulan-e2e",
                            "model_id": "eleven_v4",
                            "language_code": "zh",
                            "output_format": "pcm_24000",
                            "base_url": f"http://127.0.0.1:{backend_port}",
                        }
                    },
                    "Memory": {"nomem": {"type": "nomem"}},
                    "Intent": {"nointent": {"type": "nointent"}},
                    "xinchao": {
                        "enabled": True,
                        "bridge_url": f"http://127.0.0.1:{bridge_port}/v1/turns",
                        "bridge_token": bridge_token,
                        "timeout_seconds": 10.0,
                        "idle_reset_seconds": 120.0,
                        "wake_words": ["你好顾岚"],
                    },
                }

                ws_server = WebSocketServer(config)
                ws_server._vad = _StubVAD()
                ws_server._asr = _StubASR()
                ws_server._llm = None
                ws_server._memory = None
                ws_server._intent = None

                # Wrap handle_connection to grab ConnectionHandler for ASR trigger injection
                orig_handle = ws_server._handle_connection

                async def capture_conn(ws):
                    await orig_handle(ws)

                async with websockets.serve(capture_conn, "127.0.0.1", 0) as server:
                    # Monkey-patch ConnectionHandler.__init__ briefly to inspect active conn
                    from core import websocket_server as ws_mod

                    orig_cls = ws_mod.ConnectionHandler

                    def spy_handler(*args, **kwargs):
                        h = orig_cls(*args, **kwargs)
                        active_handlers.append(h)
                        return h

                    ws_mod.ConnectionHandler = spy_handler
                    try:
                        ws_port = server.sockets[0].getsockname()[1]
                        uri = f"ws://127.0.0.1:{ws_port}/xiaozhi/v1/?device-id=11:22:33:44:55:66"
                        async with websockets.connect(uri) as client:
                            await client.send(
                                json.dumps(
                                    {
                                        "type": "hello",
                                        "version": 1,
                                        "transport": "websocket",
                                        "audio_params": {
                                            "format": "opus",
                                            "sample_rate": 24000,
                                            "channels": 1,
                                            "frame_duration": 60,
                                        },
                                    }
                                )
                            )
                            hello_ack = json.loads(await asyncio.wait_for(client.recv(), timeout=5.0))
                            self.assertEqual(hello_ack["type"], "hello")

                            conn = active_handlers[0]
                            # Wait for background TTS channel setup
                            for _ in range(60):
                                if conn.tts is not None and conn.tts.conn is not None:
                                    break
                                await asyncio.sleep(0.05)

                            # 1) Wake-word only -> ready cue without hitting bridge/gateway
                            await client.send(
                                json.dumps(
                                    {"type": "listen", "state": "detect", "text": "你好顾岚"}
                                )
                            )
                            wake_events = []
                            while True:
                                pkt = await asyncio.wait_for(client.recv(), timeout=5.0)
                                if isinstance(pkt, bytes):
                                    wake_events.append(("opus", len(pkt)))
                                else:
                                    obj = json.loads(pkt)
                                    wake_events.append((obj.get("type"), obj.get("state") or obj.get("kind")))
                                    if obj.get("type") == "tts" and obj.get("state") == "stop":
                                        break
                            self.assertEqual(len(backend_state.gateway_calls), 0)
                            self.assertTrue(any(e[0] == "opus" for e in wake_events))

                            # 2) Utterance -> gateway + ElevenLabs v4 -> WS sequence
                            await startToChat(conn, "你好顾岚，今天过得怎么样？")
                            turn_events = []
                            while True:
                                pkt = await asyncio.wait_for(client.recv(), timeout=8.0)
                                if isinstance(pkt, bytes):
                                    turn_events.append(("opus", len(pkt)))
                                else:
                                    obj = json.loads(pkt)
                                    turn_events.append((obj.get("type"), obj.get("state") or obj.get("kind")))
                                    if obj.get("type") == "tts" and obj.get("state") == "stop":
                                        break

                            non_opus = [e for e in turn_events if e[0] != "opus"]
                            opus_count = sum(1 for e in turn_events if e[0] == "opus")
                            self.assertEqual(
                                non_opus,
                                [
                                    ("stt", None),
                                    ("llm", "thinking"),
                                    ("llm", "chat"),
                                    ("tts", "start"),
                                    ("tts", "sentence_start"),
                                    ("tts", "stop"),
                                ],
                            )
                            self.assertEqual(opus_count, 4)  # 240ms / 60ms
                            self.assertEqual(len(backend_state.gateway_calls), 1)
                            self.assertEqual(len(backend_state.tts_calls), 1)
                            self.assertEqual(
                                backend_state.tts_calls[0][1]["model_id"], "eleven_v4"
                            )

                            # 3) Slow turn interrupted by client abort
                            backend_state.slow_mode.set()
                            await startToChat(conn, "测试语音打断")
                            # Wait until stt + thinking arrive
                            saw_thinking = False
                            for _ in range(10):
                                pkt = await asyncio.wait_for(client.recv(), timeout=3.0)
                                obj = json.loads(pkt)
                                if obj.get("type") == "llm" and obj.get("kind") == "thinking":
                                    saw_thinking = True
                                    break
                            self.assertTrue(saw_thinking)
                            await client.send(json.dumps({"type": "abort", "reason": "wake_word_detected"}))
                            abort_stop = json.loads(await asyncio.wait_for(client.recv(), timeout=3.0))
                            self.assertEqual(abort_stop.get("type"), "tts")
                            self.assertEqual(abort_stop.get("state"), "stop")
                            await asyncio.sleep(0.2)
                            # Cancelled before slow gateway returned -> TTS must not fire!
                            self.assertEqual(len(backend_state.tts_calls), 1)
                    finally:
                        ws_mod.ConnectionHandler = orig_cls

            asyncio.run(run_ws_flow())
        finally:
            bridge_proc.terminate()
            try:
                bridge_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                bridge_proc.kill()
            mock_backend.shutdown()


if __name__ == "__main__":
    unittest.main()
