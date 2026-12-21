"""
What a customer gets for each way the Voxist API closes a connection.

Everything here runs against a WebSocket server in this process that closes
with the code and text under test. No request leaves the machine.
"""

import asyncio
import contextlib
import time

import numpy as np
import pytest
from aiohttp import web
from livekit.agents import APIConnectionError
from livekit.agents.types import APIConnectOptions

from livekit import rtc
from livekit.plugins.voxist import (
    AuthenticationError,
    InsufficientBalanceError,
    SessionRefusedError,
    VoxistSTT,
    close_codes,
)
from livekit.plugins.voxist.exceptions import ConnectionError as VoxistConnectionError

pytestmark = pytest.mark.no_auto_mock_token

FINALIZE_LIMIT = "Too many refused finalize requests"
SESSION_CAP = "Too many concurrent sessions for this account (max 5); retry in 30 s or later"

# code, text, exception, words the message must contain
FINAL = [
    (4401, "API key revoked", AuthenticationError, "key was revoked"),
    (4402, "credit_limit_reached", InsufficientBalanceError, "used up its credit"),
    (4403, "medical requires a contract", AuthenticationError, "medical"),
    (4423, "account suspended", AuthenticationError, "suspended or closed"),
    (1008, "Unsupported language code: xx", SessionRefusedError, "Unsupported language"),
    (1008, "Unsupported sample rate", SessionRefusedError, "Unsupported sample rate"),
    (1008, "Text rate limit exceeded", SessionRefusedError, "Text rate limit"),
    (1008, "Audio received after Done", SessionRefusedError, "Audio received after"),
    (1008, "Invalid API key", AuthenticationError, "Invalid API key"),
    (1008, "Insufficient balance", InsufficientBalanceError, "Insufficient balance"),
]

# code, text, words the message must contain
RETRIED = [
    (1008, "", "too many connections"),
    (1008, FINALIZE_LIMIT, FINALIZE_LIMIT),
    (1013, "", "cannot take this session right now"),
    (1013, "ASR engine unavailable, try again shortly", "ASR engine unavailable"),
    (1013, "Client not reading", "Client not reading"),
    (1011, "ASR engine connection lost", "ASR engine connection lost"),
    (1001, "", "close code 1001"),
    (4008, "idle timeout", "long time without audio"),
]


def ids(rows):
    return [f"{row[0]}-{row[1][:24] or 'no text'}" for row in rows]


class StandInServer:
    """Closes connection n as `closes[n]` says; a connection past the list works."""

    def __init__(self):
        self.closes: list[tuple[int, str]] = []
        self.when = "audio"  # or "connect", "done"
        self.dialed_at: list[float] = []
        self.audio_after_dial: list[int] = []

    async def __aenter__(self):
        app = web.Application()
        app.router.add_get("/websocket", self._token)
        app.router.add_get("/ws", self._ws)
        self._runner = web.AppRunner(app, shutdown_timeout=0.1)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.url = f"ws://127.0.0.1:{port}/ws"
        return self

    async def __aexit__(self, *exc):
        await self._runner.cleanup()

    async def _token(self, request):
        return web.json_response({"url": f"{self.url}?token=t"})

    async def _ws(self, request):
        n = len(self.dialed_at)
        self.dialed_at.append(time.monotonic())
        self.audio_after_dial.append(0)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        close = self.closes[n] if n < len(self.closes) else None

        async def do_close():
            await ws.close(code=close[0], message=close[1].encode())
            return ws

        if close and self.when == "connect":
            return await do_close()
        async for msg in ws:
            if msg.type.name == "BINARY":
                self.audio_after_dial[n] += len(msg.data)
                if close and self.when == "audio":
                    return await do_close()
            elif msg.data == "Done":
                if close:
                    return await do_close()
                await ws.send_json({"type": "final", "text": "hello", "segment": 0})
                await ws.close()
        return ws

    def stt(self, **kwargs):
        return VoxistSTT(api_key="voxist_test", base_url=self.url, **kwargs)


@pytest.fixture
async def server():
    async with StandInServer() as running:
        yield running


@pytest.fixture
def short_pauses(monkeypatch):
    monkeypatch.setattr(close_codes, "BUSY_PAUSES", (0.02,))
    monkeypatch.setattr(close_codes, "CONNECTION_LIMIT_PAUSES", (0.02,))


def tone(ms=100):
    n = 16 * ms
    pcm = (np.sin(np.arange(n) / 5) * 8000).astype(np.int16)
    return rtc.AudioFrame(pcm.tobytes(), 16000, 1, n)


async def run_session(stt, *, max_retry=2, end_after=0.6):
    """Speak, end the input, and return (final texts, exception, error events)."""
    errors = []
    stt.on("error", errors.append)
    stream = stt.stream(
        conn_options=APIConnectOptions(max_retry=max_retry, retry_interval=0.05, timeout=5)
    )

    async def speak():
        stop = time.monotonic() + end_after
        with contextlib.suppress(RuntimeError):  # the stream ended first
            while time.monotonic() < stop:
                stream.push_frame(tone())
                await asyncio.sleep(0.02)
            stream.end_input()

    speaking = asyncio.create_task(speak())
    texts, failure = [], None

    async def listen():
        async for event in stream:
            if event.type.name == "FINAL_TRANSCRIPT":
                texts.append(event.alternatives[0].text)

    try:
        await asyncio.wait_for(listen(), timeout=15)
    except Exception as e:
        failure = e
    finally:
        await speaking
        await stream.aclose()
        await stt.aclose()
    return texts, failure, errors


class TestLiveSession:
    @pytest.mark.parametrize("code,text,kind,words", FINAL, ids=ids(FINAL))
    async def test_a_refusal_stops_at_once_and_says_why(
        self, server, code, text, kind, words
    ):
        server.closes = [(code, text)] * 5
        texts, failure, errors = await run_session(server.stt())

        assert type(failure) is kind, repr(failure)
        assert words in str(failure)
        assert f"close code {code}" in str(failure)
        assert len(server.dialed_at) == 1, "a refusal must not be dialed again"
        assert [e.recoverable for e in errors] == [False]

    @pytest.mark.parametrize("code,text,words", RETRIED, ids=ids(RETRIED))
    async def test_a_passing_close_is_dialed_again(
        self, server, short_pauses, code, text, words
    ):
        server.closes = [(code, text)]
        texts, failure, errors = await run_session(server.stt())

        assert failure is None
        assert texts == ["hello"]
        assert len(server.dialed_at) == 2
        assert [e.recoverable for e in errors] == [True]
        assert words in str(errors[0].error)
        assert f"close code {code}" in str(errors[0].error)

    @pytest.mark.parametrize(
        "text", ["Unsupported sample rate", "Audio received after Done"]
    )
    async def test_1008_does_not_blame_the_key_or_the_balance(self, server, text):
        server.closes = [(1008, text)]
        _, failure, _ = await run_session(server.stt())
        for word in ("key", "balance", "credit"):
            assert word not in str(failure).lower()

    @pytest.mark.parametrize("code,text", [(1008, ""), (1013, "")])
    async def test_a_busy_server_ends_with_its_own_reason(
        self, server, short_pauses, code, text
    ):
        server.closes = [(code, text)] * 9
        _, failure, errors = await run_session(server.stt(), max_retry=2)

        assert isinstance(failure, APIConnectionError)
        assert f"close code {code}" in str(failure), str(failure)
        assert len(server.dialed_at) == 3
        assert [e.recoverable for e in errors] == [True, True, False]

    async def test_the_pause_does_not_restart_the_retry_count(
        self, server, monkeypatch
    ):
        """livekit-agents 1.8.8 starts its count again after an attempt longer
        than the connect timeout. Pauses longer than that must still end."""
        from livekit.agents.stt import RecognizeStream

        monkeypatch.setattr(close_codes, "BUSY_PAUSES", (0.02,))
        original = RecognizeStream._emit_error

        def emit_and_restart_the_count(self, error, recoverable):
            original(self, error, recoverable)
            self._num_retries = -1

        monkeypatch.setattr(RecognizeStream, "_emit_error", emit_and_restart_the_count)
        server.closes = [(1013, "")] * 9
        _, failure, _ = await run_session(server.stt(), max_retry=2)

        assert isinstance(failure, APIConnectionError)
        assert len(server.dialed_at) == 3

    @pytest.mark.parametrize("code,text", [(1008, ""), (1013, "")])
    async def test_a_busy_server_is_given_the_pause(
        self, server, monkeypatch, code, text
    ):
        monkeypatch.setattr(close_codes, "BUSY_PAUSES", (0.5,))
        monkeypatch.setattr(close_codes, "CONNECTION_LIMIT_PAUSES", (0.5,))
        server.closes = [(code, text)]
        texts, failure, _ = await run_session(server.stt(), end_after=1.0)

        assert (texts, failure) == (["hello"], None)
        # livekit's own first retry comes after 0.1 s
        assert server.dialed_at[1] - server.dialed_at[0] >= 0.5

    async def test_a_lost_engine_is_not_made_to_wait(self, server, monkeypatch):
        monkeypatch.setattr(close_codes, "BUSY_PAUSES", (5.0,))
        server.closes = [(1011, "ASR engine connection lost")]
        await run_session(server.stt())
        assert server.dialed_at[1] - server.dialed_at[0] < 1.0

    async def test_after_4008_it_dials_only_when_there_is_audio(self, server):
        server.closes = [(4008, "idle timeout")]
        stt = server.stt()
        stream = stt.stream(
            conn_options=APIConnectOptions(max_retry=2, retry_interval=0.05, timeout=5)
        )
        try:
            stream.push_frame(tone())
            stream.flush()
            await asyncio.sleep(0.8)
            assert len(server.dialed_at) == 1, "dialed without any audio to send"

            stream.push_frame(tone())
            await asyncio.sleep(0.4)
            assert len(server.dialed_at) == 2
            assert server.audio_after_dial[1] > 0

            stream.end_input()
            texts = [
                e.alternatives[0].text
                async for e in stream
                if e.type.name == "FINAL_TRANSCRIPT"
            ]
            assert texts == ["hello"]
        finally:
            await stream.aclose()
            await stt.aclose()

    async def test_a_stream_waiting_for_audio_can_be_closed(self, server):
        server.closes = [(4008, "idle timeout")]
        stt = server.stt()
        stream = stt.stream(
            conn_options=APIConnectOptions(max_retry=2, retry_interval=0.05, timeout=5)
        )
        stream.push_frame(tone())
        await asyncio.sleep(0.5)
        await asyncio.wait_for(stream.aclose(), timeout=1.0)
        await stt.aclose()
        assert len(server.dialed_at) == 1

    async def test_a_refusal_after_done_is_the_reported_cause(self, server):
        server.when = "done"
        server.closes = [(4402, "credit_limit_reached")]
        _, failure, _ = await run_session(server.stt(), end_after=0.2)
        assert type(failure) is InsufficientBalanceError, repr(failure)
        assert len(server.dialed_at) == 1

    async def test_a_send_that_fails_first_does_not_hide_the_close(
        self, server, monkeypatch
    ):
        """The send task can notice the dead socket before the receive task
        has read why it died."""
        from livekit.plugins.voxist.stream import VoxistSTTStream

        original = VoxistSTTStream._recv_results_task

        async def late_reader(self):
            await asyncio.sleep(0.3)
            await original(self)

        async def failing_send(self):
            await asyncio.sleep(0.1)
            raise APIConnectionError("WebSocket send failed: closing transport")

        monkeypatch.setattr(VoxistSTTStream, "_recv_results_task", late_reader)
        monkeypatch.setattr(VoxistSTTStream, "_send_audio_task", failing_send)
        server.when = "connect"
        server.closes = [(4401, "API key revoked")]
        _, failure, _ = await run_session(server.stt())
        assert type(failure) is AuthenticationError, repr(failure)

    @pytest.mark.parametrize("code,text,kind,words", FINAL[:5], ids=ids(FINAL[:5]))
    async def test_a_refusal_before_the_config_message(
        self, server, monkeypatch, code, text, kind, words
    ):
        """Hotwords make the plugin send first, on a socket nobody reads yet."""
        import aiohttp

        async def failing_send(self, *args, **kwargs):
            raise ConnectionResetError("Cannot write to closing transport")

        monkeypatch.setattr(aiohttp.ClientWebSocketResponse, "send_str", failing_send)
        server.when = "connect"
        server.closes = [(code, text)]
        _, failure, _ = await run_session(server.stt(hotwords=["Acme"]))
        assert type(failure) is kind, repr(failure)
        assert words in str(failure)
        assert len(server.dialed_at) == 1

    async def test_a_busy_server_before_the_config_message_is_given_the_pause(
        self, server, monkeypatch
    ):
        import aiohttp

        monkeypatch.setattr(close_codes, "BUSY_PAUSES", (0.5,))
        original = aiohttp.ClientWebSocketResponse.send_str
        calls = []

        async def fails_once(self, *args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise ConnectionResetError("Cannot write to closing transport")
            await original(self, *args, **kwargs)

        monkeypatch.setattr(aiohttp.ClientWebSocketResponse, "send_str", fails_once)
        server.when = "connect"
        server.closes = [(1013, "")]
        texts, failure, _ = await run_session(
            server.stt(hotwords=["Acme"]), end_after=1.0
        )
        assert (texts, failure) == (["hello"], None)
        assert server.dialed_at[1] - server.dialed_at[0] >= 0.5


class TestStartCheck:
    @pytest.mark.parametrize("code,text,kind,words", FINAL, ids=ids(FINAL))
    async def test_a_refusal_is_settled(
        self, server, monkeypatch, code, text, kind, words
    ):
        monkeypatch.setattr(VoxistSTT, "READINESS_RETRY_COOLDOWN_SECONDS", 0.1)
        server.when = "connect"
        server.closes = [(code, text)]
        stt = server.stt()
        try:
            assert await stt.wait_for_initialization(timeout=5) is False
            assert type(stt.initialization_error) is kind
            assert words in str(stt.initialization_error)

            await asyncio.sleep(0.2)
            assert await stt.wait_for_initialization(timeout=5) is False
            assert len(server.dialed_at) == 1, "a refusal must not be probed again"
        finally:
            await stt.aclose()

    @pytest.mark.parametrize("code,text,words", RETRIED, ids=ids(RETRIED))
    async def test_a_passing_close_can_be_checked_again(
        self, server, monkeypatch, code, text, words
    ):
        monkeypatch.setattr(VoxistSTT, "READINESS_RETRY_COOLDOWN_SECONDS", 0.1)
        server.when = "connect"
        server.closes = [(code, text)]
        stt = server.stt()
        try:
            assert await stt.wait_for_initialization(timeout=5) is False
            assert type(stt.initialization_error) is VoxistConnectionError
            assert words in str(stt.initialization_error)

            await asyncio.sleep(0.2)
            assert await stt.wait_for_initialization(timeout=5) is True
        finally:
            await stt.aclose()


class TestPauses:
    def test_the_connection_limit_pauses_cover_its_minute(self):
        pauses = [close_codes.redial_pause(1008, "", n) for n in (1, 2, 3)]
        assert sum(pauses) >= 60
        assert pauses == sorted(pauses)
        assert close_codes.redial_pause(1008, "", 9) == pauses[-1]

    def test_the_wait_the_server_asks_for_is_used(self):
        assert close_codes.redial_pause(1013, SESSION_CAP, 1) == 30
        assert close_codes.redial_pause(1013, "retry in 9000 s", 1) == 60

    def test_an_unread_text_is_not_taken_for_no_text(self):
        """1008 without a text means the connection limit. A text the plugin
        could not read must not be reported as that."""
        assert "too many connections" not in close_codes.retry_message(1008, None)
        assert close_codes.redial_pause(1008, None, 1) == 0
        assert close_codes.final_error(1008, None) is None
