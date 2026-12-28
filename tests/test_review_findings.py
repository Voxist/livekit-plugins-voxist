"""
Ends of sessions, turns, start-up and usage, against a server in this process.

No request leaves the machine. Each test gives the server a handler that
receives the socket and the number of the connection (from 0).
"""

import asyncio
import contextlib
import time
from unittest.mock import patch

import numpy as np
import pytest
from aiohttp import ClientSession, ClientWebSocketResponse, web
from livekit.agents import APIConnectionError
from livekit.agents.stt import SpeechEventType
from livekit.agents.types import APIConnectOptions

from livekit import rtc
from livekit.plugins.voxist import ConfigurationError, VoxistSTT
from livekit.plugins.voxist._wait import wait_for
from livekit.plugins.voxist.connection import VoxistDialer
from livekit.plugins.voxist.exceptions import TranscriptLostError
from livekit.plugins.voxist.stream import VoxistSTTStream
from livekit.plugins.voxist.stt import InitializationState

pytestmark = pytest.mark.no_auto_mock_token

START = SpeechEventType.START_OF_SPEECH
INTERIM = SpeechEventType.INTERIM_TRANSCRIPT
FINAL = SpeechEventType.FINAL_TRANSCRIPT
END = SpeechEventType.END_OF_SPEECH


class Server:
    def __init__(self, handler):
        self.handler = handler
        self.dials = 0
        self.open = 0
        self.token_delay = 0.0
        self.token_requests = 0
        self.audio = []  # bytes per connection

    async def __aenter__(self):
        app = web.Application()
        app.router.add_get("/websocket", self._token)
        app.router.add_get("/ws", self._ws)
        self._runner = web.AppRunner(app, shutdown_timeout=0.1)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.url = f"ws://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/ws"
        return self

    async def __aexit__(self, *exc):
        await self._runner.cleanup()

    async def _token(self, request):
        self.token_requests += 1
        await asyncio.sleep(self.token_delay)
        return web.json_response({"url": f"{self.url}?token=t"})

    async def _ws(self, request):
        n, self.dials = self.dials, self.dials + 1
        self.audio.append(bytearray())
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.open += 1
        try:
            await self.handler(Socket(self, ws, request, n), n)
        finally:
            self.open -= 1
        return ws

    def stt(self, **kwargs):
        return VoxistSTT(api_key="voxist_test", base_url=self.url, **kwargs)


class Socket:
    def __init__(self, server, ws, request, n):
        self.ws, self.request, self.audio = ws, request, server.audio[n]

    async def until_done(self):
        async for msg in self.ws:
            if msg.type.name == "BINARY":
                self.audio.extend(msg.data)
            elif msg.data == "Done":
                return

    async def until_audio(self):
        async for msg in self.ws:
            if msg.type.name == "BINARY":
                self.audio.extend(msg.data)
                return

    async def stay_open(self):
        async for msg in self.ws:
            if msg.type.name == "BINARY":
                self.audio.extend(msg.data)

    async def final(self, text, segment=0):
        await self.ws.send_json({"type": "final", "text": text, "segment": segment})

    async def partial(self, text, segment=0):
        await self.ws.send_json({"type": "partial", "text": text, "segment": segment})

    async def finish(self):
        await self.ws.send_str("Done!")
        await self.ws.send_json({"type": "done"})

    def drop(self):
        self.request.transport.abort()


def tone(ms=100, rate=16000, hz=440, start=0):
    t = (np.arange(rate * ms // 1000) + start) / rate
    pcm = (np.sin(2 * np.pi * hz * t) * 8000).astype(np.int16)
    return rtc.AudioFrame(pcm.tobytes(), rate, 1, len(pcm))


async def listen(stream, limit=15):
    events = []

    async def read():
        async for event in stream:
            events.append(event)

    await asyncio.wait_for(read(), timeout=limit)
    return events


async def session(stt, frames=5, **options):
    """Push `frames` of 100 ms, end the input, return (events, seconds after it)."""
    stream = stt.stream(**options)
    try:
        for _ in range(frames):
            stream.push_frame(tone())
        stream.end_input()
        started = time.monotonic()
        events = await listen(stream)
        return events, time.monotonic() - started
    finally:
        await stream.aclose()
        await stt.aclose()


def texts(events):
    return [e.alternatives[0].text for e in events if e.type == FINAL]


async def wait_until(condition, limit=3.0):
    stop = time.monotonic() + limit
    while not condition():
        assert time.monotonic() < stop, "it never happened"
        await asyncio.sleep(0.02)


class TestEndOfSession:
    async def test_a_second_final_that_takes_its_time_is_delivered(self):
        async def handler(s, n):
            await s.until_done()
            await s.final("first")
            await asyncio.sleep(0.8)
            await s.final("second", 1)
            await s.finish()

        async with Server(handler) as server:
            events, _ = await session(server.stt())
        assert texts(events) == ["first", "second"]

    async def test_a_final_after_long_partials_is_delivered(self, monkeypatch):
        monkeypatch.setattr(VoxistSTTStream, "SESSION_DRAIN_TIMEOUT_SECONDS", 0.4)

        async def handler(s, n):
            await s.until_done()
            for _ in range(8):
                await s.partial("still")
                await asyncio.sleep(0.1)
            await s.final("still here")
            await s.finish()

        async with Server(handler) as server:
            events, _ = await session(server.stt())
        assert texts(events) == ["still here"]

    async def test_partials_without_end_do_not_hold_the_stream(self, monkeypatch):
        monkeypatch.setattr(VoxistSTTStream, "SESSION_DRAIN_TIMEOUT_SECONDS", 0.4)
        monkeypatch.setattr(VoxistSTTStream, "SESSION_DRAIN_MAX_SECONDS", 1.0)

        async def handler(s, n):
            await s.until_done()
            await s.final("said")
            while not s.ws.closed:
                await s.partial("more", 1)
                await asyncio.sleep(0.1)

        async with Server(handler) as server:
            events, seconds = await session(server.stt())
        assert texts(events) == ["said"]
        assert 0.9 < seconds < 2.0

    async def test_the_api_saying_done_ends_it_while_the_socket_stays_open(self):
        async def handler(s, n):
            await s.until_audio()
            await s.final("bonjour")
            await s.until_done()
            await s.finish()
            await s.stay_open()

        async with Server(handler) as server:
            events, seconds = await session(server.stt())
        assert texts(events) == ["bonjour"]
        assert seconds < 1.0

    async def test_a_done_before_ours_ends_nothing(self):
        async def handler(s, n):
            await s.until_audio()
            await s.ws.send_json({"type": "done"})
            await s.partial("la")
            await s.until_done()
            await asyncio.sleep(0.3)
            await s.final("late")
            await s.finish()

        async with Server(handler) as server:
            stt = server.stt()
            stream = stt.stream()
            stream.push_frame(tone())
            while (await asyncio.wait_for(stream.__anext__(), 3)).type != INTERIM:
                pass  # its partial came behind the early "done"
            stream.push_frame(tone())
            stream.end_input()
            events = await listen(stream)
            await stt.aclose()
        assert texts(events) == ["late"]

    @pytest.mark.parametrize("how", ["error", "drop"])
    async def test_a_failure_after_the_end_keeps_what_was_delivered(self, how):
        async def handler(s, n):
            await s.until_audio()
            await s.final("bonjour")
            await s.until_done()
            if how == "drop":
                s.drop()
            else:
                await s.ws.send_json({"type": "error", "message": "engine gone"})
                await s.stay_open()

        async with Server(handler) as server:
            stt, errors = server.stt(), []
            stt.on("error", errors.append)
            events, _ = await session(stt)
            assert server.dials == 1
        assert texts(events) == ["bonjour"]
        assert errors == []

    async def test_a_failure_with_nothing_delivered_says_what_went_wrong(self):
        async def handler(s, n):
            await s.until_done()
            await s.ws.send_json({"type": "error", "message": "engine gone"})
            await s.stay_open()

        async with Server(handler) as server:
            stt, errors = server.stt(), []
            stt.on("error", errors.append)
            with pytest.raises(TranscriptLostError, match="engine gone"):
                await session(stt)
        assert [e.recoverable for e in errors] == [False]


    @pytest.mark.parametrize("how", ["error", "drop", "close"])
    async def test_a_turn_lost_on_a_later_connection_is_not_a_success(self, how):
        """The first connection's final says nothing about the second's audio."""

        async def handler(s, n):
            await s.until_audio()
            if n == 0:
                await s.final("turn one")
                s.drop()
                return
            await s.until_done()
            if how == "error":
                await s.ws.send_json({"type": "error", "message": "engine gone"})
                await s.stay_open()
            elif how == "drop":
                s.drop()
            else:
                await s.ws.close(code=1011, message=b"engine gone")

        async with Server(handler) as server:
            stt, errors, got = server.stt(), [], []
            stt.on("error", errors.append)
            stream = stt.stream(conn_options=APIConnectOptions(retry_interval=0.01))
            stream.push_frame(tone())
            await wait_until(lambda: server.dials == 1)

            async def read():
                async for event in stream:
                    got.append(event)

            reading = asyncio.create_task(read())
            stream.push_frame(tone())
            await wait_until(lambda: texts(got))
            await wait_until(lambda: errors)
            for _ in range(20):
                stream.push_frame(tone())
            await wait_until(lambda: server.dials == 2)
            stream.end_input()
            cause = "no transcript was produced" if how == "drop" else "engine gone"
            with pytest.raises(TranscriptLostError, match=cause):
                await asyncio.wait_for(reading, 10)
            await stt.aclose()
        assert texts(got) == ["turn one"]
        assert errors[-1].recoverable is False

    @pytest.mark.parametrize("answer", [None, "", "turn two"])
    async def test_the_input_ending_before_the_redial_does_not_hide_it(self, answer):
        """The second connection fails first, the input ends during the pause."""

        async def handler(s, n):
            await s.until_audio()
            if n == 0:
                await s.final("turn one")
                s.drop()
                return
            while len(s.audio) < 32000:
                await s.until_audio()
            if answer is not None:
                await s.final(answer)
            await s.ws.send_json({"type": "error", "message": "engine gone"})
            await s.stay_open()

        async with Server(handler) as server:
            stt, errors, got = server.stt(), [], []
            stt.on("error", errors.append)
            stream = stt.stream(conn_options=APIConnectOptions(retry_interval=0.5))
            stream.push_frame(tone())

            async def read():
                async for event in stream:
                    got.append(event)

            reading = asyncio.create_task(read())
            stream.push_frame(tone())
            await wait_until(lambda: len(errors) == 1)
            for _ in range(10):
                stream.push_frame(tone())
            await wait_until(lambda: len(errors) == 2)
            stream.end_input()
            if answer is None:
                with pytest.raises(TranscriptLostError, match="engine gone"):
                    await asyncio.wait_for(reading, 10)
            else:  # the engine did answer, if only that it heard no words
                await asyncio.wait_for(reading, 10)
            await stt.aclose()
            assert server.dials == 2
        assert texts(got) == ["turn one"] + ([answer] if answer else [])

    async def test_empty_finals_do_not_hold_the_stream(self, monkeypatch):
        monkeypatch.setattr(VoxistSTTStream, "SESSION_DRAIN_TIMEOUT_SECONDS", 0.6)

        async def handler(s, n):
            await s.until_done()
            await s.final("said")
            while not s.ws.closed:
                await s.final("", 1)
                await asyncio.sleep(0.1)

        async with Server(handler) as server:
            events, seconds = await session(server.stt())
        assert texts(events) == ["said"]
        assert seconds < 1.5

    async def test_an_empty_final_behind_an_early_ack_is_not_the_answer(self):
        async def handler(s, n):
            await s.until_done()
            await s.ws.send_str("Done!")
            await s.final("")
            await asyncio.sleep(1.0)
            await s.final("whole", 1)
            await s.ws.close()

        async with Server(handler) as server:
            events, _ = await session(server.stt())
        assert texts(events) == ["whole"]


class TestEndOfSpeech:
    async def test_each_final_ends_a_turn_and_the_next_text_starts_one(self):
        async def handler(s, n):
            await s.until_audio()
            await s.partial("un")
            await s.final("un deux")
            await s.final("", 1)
            await s.partial("trois", 2)
            await s.final("", 2)  # cadence: nobody stopped speaking
            await s.partial("trois quatre", 2)
            await s.final("trois quatre", 2)
            await s.until_done()
            await s.finish()

        async with Server(handler) as server:
            events, _ = await session(server.stt(enable_metrics=False))
        assert [e.type for e in events] == [
            START, INTERIM, FINAL, END,
            START, INTERIM, INTERIM, FINAL, END,
        ]  # fmt: skip

    async def test_it_comes_while_the_stream_is_still_open(self):
        async def handler(s, n):
            await s.until_audio()
            await s.final("bonjour")
            await s.stay_open()

        async with Server(handler) as server:
            stt = server.stt()
            stream = stt.stream()
            stream.push_frame(tone(200))
            got = []
            while not got or got[-1] != END:
                got.append((await asyncio.wait_for(stream.__anext__(), 3)).type)
            assert got == [START, FINAL, END]
            await stream.aclose()
            await stt.aclose()


class TestRetryCount:
    @staticmethod
    def handler(alive, losses):
        async def handle(s, n):
            if n < losses:
                await s.until_audio()
                await asyncio.sleep(alive)
                await s.final("")
                await asyncio.sleep(0.05)
                s.drop()
            else:
                await s.until_done()
                await s.final("bonjour")
                await s.finish()

        return handle

    async def run(self, server):
        stt = server.stt()
        stream = stt.stream(
            conn_options=APIConnectOptions(max_retry=1, retry_interval=0.01, timeout=0.3)
        )

        async def speak():
            with contextlib.suppress(RuntimeError):  # the stream ended first
                while server.dials < 5:
                    stream.push_frame(tone(20))
                    await asyncio.sleep(0.02)
                stream.push_frame(tone())
                stream.end_input()

        speaking = asyncio.create_task(speak())
        try:
            return await listen(stream)
        finally:
            speaking.cancel()
            await stream.aclose()
            await stt.aclose()

    async def test_losses_far_apart_do_not_add_up_in_silence(self):
        async with Server(self.handler(alive=0.4, losses=4)) as server:
            events = await self.run(server)
            assert server.dials == 5
        assert texts(events) == ["bonjour"]

    async def test_an_engine_that_keeps_crashing_is_not_dialed_forever(self):
        async with Server(self.handler(alive=0.0, losses=99)) as server:
            with pytest.raises(Exception, match="after 1 attempts"):
                await self.run(server)
            assert server.dials == 2


class TestClosing:
    """Told to stop at the very moment something completes (Python < 3.12)."""

    @staticmethod
    def cancel_as_it_completes(monkeypatch, cls, method, victim):
        real = getattr(cls, method)

        async def wrapped(self, *args, **kwargs):
            result = await real(self, *args, **kwargs)
            if victim:
                asyncio.get_running_loop().call_soon(victim.pop().cancel)
            return result

        monkeypatch.setattr(cls, method, wrapped)

    @pytest.mark.parametrize("moment", ["dial", "send", "close"])
    async def test_a_stream_ends_and_leaves_no_connection(self, monkeypatch, moment):
        cls, method = {
            "dial": (ClientSession, "_ws_connect"),
            "send": (ClientWebSocketResponse, "send_bytes"),
            "close": (ClientWebSocketResponse, "close"),
        }[moment]
        victim = []
        self.cancel_as_it_completes(monkeypatch, cls, method, victim)

        async def handler(s, n):
            await s.until_audio()
            if moment == "close":
                await s.ws.send_json({"type": "error", "message": "gone"})
            await s.stay_open()

        async with Server(handler) as server:
            stt = server.stt()
            stream = stt.stream(conn_options=APIConnectOptions(retry_interval=0.01))
            victim.append(stream._task)
            stream.push_frame(tone())
            done, _ = await asyncio.wait({stream._task}, timeout=3)
            assert done, "still running"
            assert stream._task.cancelled()
            await stream.aclose()
            await wait_until(lambda: server.open == 0)
            await stt.aclose()

    async def test_a_close_that_shows_as_a_failed_dial_still_ends_it(self, monkeypatch):
        """Python 3.10, as the dial's time limit and aclose() coincide."""
        real, dialing = VoxistSTT._dial, asyncio.Event()

        async def timed_out(self, *args, **kwargs):
            if dialing.is_set():
                return await real(self, *args, **kwargs)
            dialing.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                raise APIConnectionError("the dial timed out") from None

        monkeypatch.setattr(VoxistSTT, "_dial", timed_out)
        async with Server(nothing) as server:
            stt = server.stt()
            stream = stt.stream(conn_options=APIConnectOptions(retry_interval=0.01))
            stream.push_frame(tone())
            await asyncio.wait_for(dialing.wait(), 3)
            closing = asyncio.create_task(stream.aclose())
            done, _ = await asyncio.wait({closing}, timeout=3)
            assert done, "aclose() still waits"
            assert server.dials == 0
            await stt.aclose()

    async def test_a_time_limit_still_limits(self):
        cancelled = []

        async def slow():
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.append(1)
                raise

        with pytest.raises(asyncio.TimeoutError):
            await wait_for(slow(), 0.05)
        assert cancelled
        assert await wait_for(asyncio.sleep(0, "x"), None) == "x"


class TestSettings:
    @pytest.mark.parametrize("chunk, overlap", [(100, 100), (50, 80), (100, -1)])
    def test_an_overlap_that_does_not_fit_is_refused_at_once(self, chunk, overlap):
        with pytest.raises(ConfigurationError, match="stride_overlap_ms"):
            VoxistSTT(api_key="k", chunk_duration_ms=chunk, stride_overlap_ms=overlap)

    async def test_a_stream_that_cannot_be_built_leaves_no_session(self):
        async def handler(s, n):
            await s.stay_open()

        async with Server(handler) as server:
            stt = server.stt()
            stt._config["stride_overlap_ms"] = 500
            with pytest.raises(ValueError):
                stt.stream()
            await asyncio.sleep(0.3)
            assert server.dials == 0
            await stt.aclose()

    @pytest.mark.parametrize("configured", [16000, 48000])
    @pytest.mark.parametrize("hz, heard", [(440, True), (10000, False)])
    async def test_sound_above_the_speech_band_does_not_fold_into_it(self, configured, hz, heard):
        async def handler(s, n):
            await s.until_done()
            await s.final("x")
            await s.finish()

        async with Server(handler) as server:
            stt = server.stt(sample_rate=configured, stride_overlap_ms=0)
            stream = stt.stream()
            for i in range(20):
                stream.push_frame(tone(50, rate=48000, hz=hz, start=i * 2400))
            stream.end_input()
            await listen(stream)
            await stt.aclose()
            sent = np.frombuffer(bytes(server.audio[0]), dtype=np.int16)
        assert len(sent) == pytest.approx(16000, abs=400)
        level = np.sqrt(np.mean(sent[2000:-2000].astype(float) ** 2))
        assert (level > 5000) if heard else (level < 100)


class TestUsage:
    async def test_it_reports_the_callers_audio_without_the_overlap(self):
        async def handler(s, n):
            await s.until_done()
            await s.final("x")
            await s.finish()

        async with Server(handler) as server:
            stt, metrics = server.stt(stride_overlap_ms=20), []
            stt.on("metrics_collected", metrics.append)
            await session(stt, frames=123)
            assert len(server.audio[0]) > 12.3 * 32000 * 1.2, "the overlap is sent"
        durations = [m.audio_duration for m in metrics]
        assert sum(durations) == pytest.approx(12.3)
        assert len(durations) == 3

    async def test_it_can_be_switched_off(self):
        async def handler(s, n):
            await s.until_done()
            await s.final("x")
            await s.finish()

        async with Server(handler) as server:
            stt, metrics = server.stt(enable_metrics=False), []
            stt.on("metrics_collected", metrics.append)
            events, _ = await session(stt, frames=60)
        assert metrics == []
        assert all(e.type != SpeechEventType.RECOGNITION_USAGE for e in events)


class TestLabelTimes:
    @staticmethod
    async def label(s, segment, start, end):
        await s.ws.send_json(
            {
                "type": "final",
                "text": "bonjour",
                "segment": segment,
                "utterances": [
                    {"speaker": "S1", "formatted_text": "bonjour", "start": start, "end": end}
                ],
            }
        )

    async def test_silence_from_a_flush_is_not_the_callers_time(self):
        """1 s, a flush with 1 s of our silence, 1 s more; the label is on the last."""

        async def handler(s, n):
            await s.ws.send_json({"type": "diarization", "status": "on"})
            await s.until_done()
            sent = len(s.audio) / 32000
            await self.label(s, 0, sent - 0.5, sent)
            await s.finish()

        async with Server(handler) as server:
            stt = server.stt(diarize=True, stride_overlap_ms=0, flush_silence_seconds=1.0)
            stream = stt.stream()
            for _ in range(10):
                stream.push_frame(tone())
            stream.flush()
            for _ in range(10):
                stream.push_frame(tone())
            stream.end_input()
            events = await listen(stream)
            await stt.aclose()
            assert len(server.audio[0]) == 3 * 32000
        final = next(e.alternatives[0] for e in events if e.type == FINAL)
        assert final.start_time == pytest.approx(1.5, abs=0.05)
        assert final.end_time == pytest.approx(2.0, abs=0.05)

    async def test_audio_skipped_on_a_slow_uplink_still_counts(self, monkeypatch):
        """1 s sent, 1 s skipped, 1 s sent; the label is on the last half second."""
        seen = []

        def full(self):
            seen.append(1)
            return 10 < len(seen) <= 20

        monkeypatch.setattr(VoxistSTTStream, "_backlog_exceeds_the_bound", full)

        async def handler(s, n):
            await s.ws.send_json({"type": "diarization", "status": "on"})
            await s.until_done()
            sent = len(s.audio) / 32000
            await self.label(s, 0, sent - 0.5, sent)
            await s.finish()

        async with Server(handler) as server:
            stt, metrics = server.stt(diarize=True, stride_overlap_ms=0), []
            stt.on("metrics_collected", metrics.append)
            events, _ = await session(stt, frames=30)
            assert len(server.audio[0]) == 2 * 32000
        final = next(e.alternatives[0] for e in events if e.type == FINAL)
        assert final.start_time == pytest.approx(2.5, abs=0.05)
        assert final.end_time == pytest.approx(3.0, abs=0.05)
        assert sum(m.audio_duration for m in metrics) == pytest.approx(2.0)

    # With 20 ms sent twice, 0.5 s and 1.0 s on the wire are 0.41 s and 0.81 s.
    @pytest.mark.parametrize("overlap, start, end", [(0, 0.5, 1.0), (20, 0.41, 0.81)])
    async def test_a_new_connection_starts_its_own_count(self, overlap, start, end):
        async def handler(s, n):
            await s.ws.send_json({"type": "diarization", "status": "on"})
            if n == 0:
                while len(s.audio) < 2 * 32000:
                    await s.until_audio()
                s.drop()
                return
            await s.until_done()
            await self.label(s, 0, 0.5, 1.0)
            await s.finish()

        async with Server(handler) as server:
            stt = server.stt(diarize=True, stride_overlap_ms=overlap)
            stream = stt.stream(conn_options=APIConnectOptions(retry_interval=0.01))
            stream.push_frame(tone())
            stream.flush()  # silence that only the first connection gets
            for _ in range(20):
                stream.push_frame(tone())
            await wait_until(lambda: server.dials == 2)
            for _ in range(20):
                stream.push_frame(tone())
            stream.end_input()
            events = await listen(stream)
            offset = stream.start_time_offset
            await stt.aclose()
        final = next(e.alternatives[0] for e in events if e.type == FINAL)
        assert final.start_time - offset == pytest.approx(start, abs=0.03)
        assert final.end_time - offset == pytest.approx(end, abs=0.03)


async def nothing(s, n):
    await s.stay_open()


class TestStartUp:
    @staticmethod
    def not_started(server):
        """As built outside an event loop: no warm-up has begun."""
        made = []

        def build():
            made.append(server.stt(validate_websocket=False))

        # A thread without a loop, like a module-level VoxistSTT(...).
        return asyncio.to_thread(build), made

    async def test_a_cancelled_wait_can_be_repeated(self):
        async with Server(nothing) as server:
            server.token_delay = 0.3
            build, made = self.not_started(server)
            await build
            stt = made[0]
            first = asyncio.create_task(stt.wait_for_initialization(5))
            await asyncio.sleep(0.1)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            assert await stt.wait_for_initialization(5)
            assert server.token_requests == 1
            await stt.aclose()

    def test_a_wait_cancelled_with_its_event_loop_can_be_repeated(self):
        """Two asyncio.run() after each other, as a script may do."""
        exchanges = []

        async def exchange(self):
            exchanges.append(1)
            if len(exchanges) == 1:
                await asyncio.sleep(30)
            return "ws://127.0.0.1:9/ws?token=t"

        stt = VoxistSTT(api_key="k", base_url="ws://127.0.0.1:9/ws", validate_websocket=False)

        async def cancelled():
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(stt.wait_for_initialization(5), 0.1)

        async def again():
            assert await stt.wait_for_initialization(5)
            await stt.aclose()

        with patch.object(VoxistDialer, "_get_token_url", exchange):
            asyncio.run(cancelled())
            asyncio.run(again())
        assert len(exchanges) == 2

    def test_a_warm_up_left_in_a_closed_event_loop_is_started_again(self):
        """A loop closed without cancelling its tasks never finishes them."""

        async def exchange(self):
            return "ws://127.0.0.1:9/ws?token=t"

        stt = VoxistSTT(api_key="k", base_url="ws://127.0.0.1:9/ws", validate_websocket=False)

        async def never():
            await asyncio.Event().wait()

        async def again():
            assert await stt.wait_for_initialization(5)
            await stt.aclose()

        old = asyncio.new_event_loop()
        left = old.create_task(never())
        old.run_until_complete(asyncio.sleep(0))
        stt._init_task, stt._init_state = left, InitializationState.RUNNING
        old.close()
        with patch.object(VoxistDialer, "_get_token_url", exchange):
            asyncio.run(again())
        left._log_destroy_pending = False

    async def test_a_new_attempt_does_not_cancel_who_already_waits(self, monkeypatch):
        monkeypatch.setattr(VoxistSTT, "READINESS_RETRY_COOLDOWN_SECONDS", 0.0)
        async with Server(nothing) as server:
            server.token_delay = 0.5
            build, made = self.not_started(server)
            await build
            stt = made[0]
            patient = asyncio.create_task(stt.wait_for_initialization(5))
            await asyncio.sleep(0.05)
            assert not await stt.wait_for_initialization(0.05)
            running = stt._init_task
            assert await stt.wait_for_initialization(5)
            assert stt._init_task is running
            assert await patient
            assert server.token_requests == 1
            await stt.aclose()

    async def test_a_dial_cancelled_midway_closes_its_connection(self, monkeypatch):
        sending = asyncio.Event()

        async def stuck(self, *args, **kwargs):
            sending.set()
            await asyncio.sleep(30)

        monkeypatch.setattr(ClientWebSocketResponse, "send_str", stuck)
        async with Server(nothing) as server:
            stt = server.stt(diarize=True)
            stream = stt.stream()
            stream.push_frame(tone())
            await asyncio.wait_for(sending.wait(), 3)
            assert server.open == 1
            await stream.aclose()
            await wait_until(lambda: server.open == 0)
            await stt.aclose()

    async def test_so_does_one_cancelled_while_it_reads_why(self, monkeypatch):
        async def fails(self, *args, **kwargs):
            raise ConnectionResetError("test")

        monkeypatch.setattr(ClientWebSocketResponse, "send_str", fails)
        monkeypatch.setattr(VoxistSTT, "READINESS_APPLICATION_GRACE_SECONDS", 30)
        async with Server(nothing) as server:
            stt = server.stt(diarize=True)
            stream = stt.stream()
            stream.push_frame(tone())
            await wait_until(lambda: server.open == 1)
            await asyncio.sleep(0.2)
            await stream.aclose()
            await wait_until(lambda: server.open == 0)
            await stt.aclose()
