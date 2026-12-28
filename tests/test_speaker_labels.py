"""Speaker labels on live transcripts (asr-all va-spkl.103).

The contract is asr-all docs/contracts/speaker-labels/live-ws.md; its recorded
examples are copied in tests/fixtures/speaker_labels/ and replayed by the mock
server. Two modes: labels off (the default, the session as it always was) and
labels on (asked WITH the finals, one FINAL_TRANSCRIPT per speaker turn).
"""

import asyncio
import json
import logging
from unittest.mock import AsyncMock

import numpy as np
import pytest
from livekit.agents.stt import SpeechEventType
from livekit.agents.types import APIConnectOptions

from livekit import rtc
from livekit.plugins.voxist import VoxistSTT
from livekit.plugins.voxist import stream as stream_module
from livekit.plugins.voxist.exceptions import ConfigurationError

from .fixtures.mock_server import MockVoxistServer, load_contract_example

LOGGER = "livekit.plugins.voxist"

# The labelled finals of with-transcript.ndjson, as LiveKit events.
EXPECTED_TURNS = [
    ("S1", "Bonjour, Madame, où avez-vous mal?", 0.64, 3.0),
    ("S2", "J'ai mal au genou droit depuis 3 semaines.", 3.0, 5.28),
    ("S1", "Vous prenez un traitement?", 7.12, 8.56),
    ("S2", "Oui, de paracétamol. Par jour.", 8.56, 11.88),
]


def frames(seconds: float, *, start: float = 0.0):
    """Non-silent 16 kHz mono frames of 100 ms (the replay only counts bytes)."""
    n = int(round(seconds * 10))
    t = np.arange(1600) / 16000
    for i in range(n):
        audio = (np.sin(2 * np.pi * 440 * (t + start + i / 10)) * 8000).astype(np.int16)
        yield rtc.AudioFrame(
            data=audio.tobytes(), sample_rate=16000, num_channels=1, samples_per_channel=1600
        )


async def collect(stream) -> list:
    events = []

    async def run():
        async for event in stream:
            events.append(event)

    await asyncio.wait_for(run(), timeout=30)
    return events


def finals(events):
    return [e.alternatives[0] for e in events if e.type == SpeechEventType.FINAL_TRANSCRIPT]


def plugin_warnings(caplog):
    return [
        r.getMessage()
        for r in caplog.records
        if r.name.startswith(LOGGER) and r.levelno >= logging.WARNING
    ]


async def start_server(example, **kw) -> MockVoxistServer:
    script = load_contract_example(example) if isinstance(example, str) else example
    server = MockVoxistServer(valid_api_key="test_key", replay=script, **kw)
    await server.start()
    return server


def make_stt(server, **kw) -> VoxistSTT:
    return VoxistSTT(
        api_key="test_key",
        base_url=f"ws://{server.host}:{server.port}/ws",
        language="fr-medical",
        validate_websocket=False,
        **kw,
    )


async def run_session(server, seconds: float, **kw):
    stt = make_stt(server, **kw)
    try:
        stream = stt.stream()
        for frame in frames(seconds):
            stream.push_frame(frame)
        stream.end_input()
        return await collect(stream)
    finally:
        await stt.aclose()


# ---------------------------------------------------------------------------
# Options


class TestOptions:
    def test_off_by_default(self):
        stt = VoxistSTT(api_key="k")
        assert stt._config["diarize"] is False
        assert stt._config["max_speakers"] is None
        assert stt.capabilities.diarization is False

    def test_on_declares_the_capability(self):
        stt = VoxistSTT(api_key="k", diarize=True, max_speakers=2)
        assert stt.capabilities.diarization is True
        assert stt._config["max_speakers"] == 2

    @pytest.mark.parametrize("value", ["yes", 1, None])
    def test_diarize_must_be_a_bool(self, value):
        with pytest.raises(ConfigurationError, match="diarize"):
            VoxistSTT(api_key="k", diarize=value)

    @pytest.mark.parametrize("value", [0, 9, 12, True, 2.0, "2"])
    def test_max_speakers_range(self, value):
        with pytest.raises(ConfigurationError, match="max_speakers"):
            VoxistSTT(api_key="k", diarize=True, max_speakers=value)

    def test_max_speakers_without_diarize_is_ignored(self, caplog):
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            stt = VoxistSTT(api_key="k", max_speakers=2)
        assert stt._config["max_speakers"] is None
        assert any("max_speakers is ignored" in m for m in plugin_warnings(caplog))


class TestConfigMessage:
    """What _dial sends right after the upgrade, before any audio."""

    @staticmethod
    def _dial_with(stt):
        ws = AsyncMock()
        dialer = AsyncMock()
        dialer.dial.return_value = ws
        stt._ensure_dialer = AsyncMock(return_value=dialer)
        return ws

    @staticmethod
    def _sent(ws):
        ws.send_str.assert_awaited_once()
        return json.loads(ws.send_str.await_args.args[0])

    async def test_off_sends_no_config_message(self):
        stt = VoxistSTT(api_key="k")
        ws = self._dial_with(stt)
        await stt._dial("fr")
        ws.send_str.assert_not_awaited()

    async def test_on_asks_for_labels_with_the_finals(self):
        stt = VoxistSTT(api_key="k", diarize=True)
        ws = self._dial_with(stt)
        await stt._dial("fr")
        assert self._sent(ws) == {
            "config": {"diarize": True, "diarize_delivery": "with_transcript"}
        }

    async def test_redial_sends_every_option_and_the_session(self):
        stt = VoxistSTT(api_key="k", diarize=True, max_speakers=2, hotwords=["genou"])
        ws = self._dial_with(stt)
        await stt._dial("fr", diarize_session="abc")
        assert self._sent(ws) == {
            "config": {
                "hotwords": ["genou"],
                "diarize": True,
                "diarize_delivery": "with_transcript",
                "max_speakers": 2,
                "diarize_session": "abc",
            }
        }

    async def test_hotwords_alone_unchanged(self):
        stt = VoxistSTT(api_key="k", hotwords=["genou"])
        ws = self._dial_with(stt)
        await stt._dial("fr")
        assert self._sent(ws) == {"config": {"hotwords": ["genou"]}}


# ---------------------------------------------------------------------------
# Labels off: the session as it always was


@pytest.mark.integration
class TestLabelsOff:
    async def test_without_example_has_no_speakers_and_no_config(self, caplog):
        server = await start_server("without")
        try:
            with caplog.at_level(logging.WARNING, logger=LOGGER):
                events = await run_session(server, 14.3)
        finally:
            await server.stop()
        got = finals(events)
        assert [f.text for f in got] == [
            "Bonjour, Madame, où avez-vous mal? J'ai mal au genou droit depuis 3 semaines.",
            "Vous prenez un traitement? Oui, de paracétamol. Par jour.",
        ]
        assert all(f.speaker_id is None for f in got)
        assert server.client_messages == []
        assert plugin_warnings(caplog) == []

    async def test_labels_sent_anyway_are_not_used(self):
        """Off means off: utterances on a final the plugin never asked about change nothing."""
        server = await start_server("with-transcript")
        try:
            events = await run_session(server, 14.3)
        finally:
            await server.stop()
        got = finals(events)
        assert len(got) == 2
        assert all(f.speaker_id is None for f in got)


# ---------------------------------------------------------------------------
# Labels on


@pytest.mark.integration
class TestLabelsWithFinals:
    async def test_times_are_the_callers_with_an_overlap(self):
        """The engine counts the 20 ms each 100 ms chunk repeats; callers do not."""
        server = await start_server("with-transcript")
        try:
            events = await run_session(
                server, 14.3, diarize=True, stride_overlap_ms=20
            )
        finally:
            await server.stop()
        got = finals(events)
        assert len(got) == len(EXPECTED_TURNS)
        for f, (_, _, start, end) in zip(got, EXPECTED_TURNS, strict=True):
            # 80 ms of new audio in each 100 ms; a repeated part adds up to 20 ms.
            assert start * 0.8 - 0.01 <= f.start_time <= start * 0.8 + 0.03
            assert end * 0.8 - 0.01 <= f.end_time <= end * 0.8 + 0.03

    async def test_one_final_per_speaker_turn(self, caplog):
        server = await start_server("with-transcript")
        try:
            with caplog.at_level(logging.INFO, logger=LOGGER):
                events = await run_session(
                    server, 14.3, diarize=True, stride_overlap_ms=0
                )
        finally:
            await server.stop()
        got = finals(events)
        assert [(f.speaker_id, f.text) for f in got] == [(s, t) for s, t, _, _ in EXPECTED_TURNS]
        for f, (_, _, start, end) in zip(got, EXPECTED_TURNS, strict=True):
            # livekit's start_time_offset is wall-clock based (about 1 us on
            # 1.8.8 for a single connection), hence the tolerance.
            assert f.start_time == pytest.approx(start, abs=0.05)
            assert f.end_time == pytest.approx(end, abs=0.05)
        assert server.client_messages == [
            (1, {"config": {"diarize": True, "diarize_delivery": "with_transcript"}})
        ]
        assert plugin_warnings(caplog) == []
        messages = caplog.text
        assert "speaker labels on" in messages
        # The resume id never reaches a log.
        assert "PyuMHn1KTmucDxorPE1eb2fiG2U0A65Kt6k-irFg49c" not in messages
        # The session still ends as one: start, finals, end.
        types = [e.type for e in events if e.type != SpeechEventType.RECOGNITION_USAGE]
        assert types[0] == SpeechEventType.START_OF_SPEECH
        assert types[-1] == SpeechEventType.END_OF_SPEECH

    async def test_reads_until_done_for_a_late_held_final(self):
        """Two finals after Done, the second held 1.5 s for its labels, and an
        engine that never closes: labels on, the plugin waits for "Done!"
        instead of stopping 0.5 s after the first."""
        script = load_contract_example("with-transcript")[0]
        labelled = [
            line
            for line in script
            if line["from"] == "api"
            and line.get("message", {}).get("type") == "final"
            and line["message"].get("text")
        ]
        head = [line for line in script if line["from"] == "client" and line.get("text") != "Done"]
        head = [line for line in head if "message" in line] + [
            line
            for line in script
            if line["from"] == "api" and line.get("message", {}).get("type") == "diarization"
        ]
        tail = [
            {"conn": 1, "at": 0, "from": "client", "text": "Done"},
            {**labelled[0], "at": 0.1},
            {**labelled[1], "at": 1.6},
            {"conn": 1, "at": 1.6, "from": "api", "text": "Done!"},
        ]
        server = await start_server([head + tail], replay_time_scale=1.0)
        try:
            events = await run_session(server, 2.0, diarize=True)
        finally:
            await server.stop()
        assert [(f.speaker_id, f.text) for f in finals(events)] == [
            (s, t) for s, t, _, _ in EXPECTED_TURNS
        ]

    async def test_turn_without_formatted_text_shows_nothing(self):
        script = load_contract_example("with-transcript")
        for line in script[0]:
            message = line.get("message", {})
            if message.get("utterances"):
                del message["utterances"][1]["formatted_text"]
        server = await start_server(script)
        try:
            events = await run_session(server, 14.3, diarize=True)
        finally:
            await server.stop()
        assert [f.speaker_id for f in finals(events)] == ["S1", "S1"]


@pytest.mark.integration
class TestOtherAnswers:
    async def test_follow_answer_gives_unlabelled_finals(self, caplog):
        """An API that delivers labels after the finals: LiveKit cannot attach
        them, so finals go out whole, with one warning and no noise."""
        server = await start_server("follow")
        try:
            with caplog.at_level(logging.WARNING, logger=LOGGER):
                events = await run_session(server, 14.3, diarize=True)
        finally:
            await server.stop()
        got = finals(events)
        assert len(got) == 2 and all(f.speaker_id is None for f in got)
        warnings = plugin_warnings(caplog)
        assert len(warnings) == 1 and "not delivered with the finals" in warnings[0]

    async def test_invalid_value_is_logged_and_the_session_goes_on(self, caplog):
        server = await start_server("invalid")
        try:
            with caplog.at_level(logging.WARNING, logger=LOGGER):
                events = await run_session(server, 9.7, diarize=True)
        finally:
            await server.stop()
        assert finals(events)
        assert all(f.speaker_id is None for f in finals(events))
        assert any(
            "speaker labels off reason=invalid_value field=max_speakers" in m
            for m in plugin_warnings(caplog)
        )

    async def test_stopped_is_logged_once_and_transcripts_go_on(self, caplog):
        server = await start_server("stopped")
        try:
            with caplog.at_level(logging.WARNING, logger=LOGGER):
                events = await run_session(server, 45.0, diarize=True)
        finally:
            await server.stop()
        assert finals(events)
        stopped = [m for m in plugin_warnings(caplog) if "reason=stopped" in m]
        assert len(stopped) == 1

    async def test_reconnect_resumes_with_every_option(self, caplog):
        """The connection is cut; the redial sends diarize, the delivery, and
        the diarize_session of the last "on", and a restart is logged."""
        server = await start_server("reconnect-lost")
        stt = make_stt(server, diarize=True, max_speakers=2)
        try:
            with caplog.at_level(logging.INFO, logger=LOGGER):
                stream = stt.stream(
                    conn_options=APIConnectOptions(max_retry=2, retry_interval=0.1, timeout=10)
                )
                task = asyncio.ensure_future(collect(stream))
                for frame in frames(7.5):
                    stream.push_frame(frame)
                for _ in range(200):
                    if server.connections_count >= 2:
                        break
                    await asyncio.sleep(0.05)
                assert server.connections_count == 2
                for frame in frames(9.7, start=7.5):
                    stream.push_frame(frame)
                stream.end_input()
                events = await task
        finally:
            await stt.aclose()
            await server.stop()
        session = "PyuMHn1KTmucDxorPE1eb2fiG2U0A65Kt6k-irFg49c"
        assert server.client_messages == [
            (
                1,
                {
                    "config": {
                        "diarize": True,
                        "diarize_delivery": "with_transcript",
                        "max_speakers": 2,
                    }
                },
            ),
            (
                2,
                {
                    "config": {
                        "diarize": True,
                        "diarize_delivery": "with_transcript",
                        "max_speakers": 2,
                        "diarize_session": session,
                    }
                },
            ),
        ]
        assert "speaker numbers start again" in caplog.text
        assert session not in caplog.text
        assert len(finals(events)) == 2


# ---------------------------------------------------------------------------
# Edge cases of a labelled final, without a socket


async def bare_stream(**config):
    from .test_stream import DEFAULT_CONFIG, make_stream, mock_event_ch

    stream = await make_stream(config={**DEFAULT_CONFIG, **config})
    ch = mock_event_ch(stream)
    return stream, ch


def emitted_finals(ch):
    return [
        call.args[0].alternatives[0]
        for call in ch.send_nowait.call_args_list
        if call.args[0].type == SpeechEventType.FINAL_TRANSCRIPT
    ]


FINAL = {"type": "final", "text": " Bonjour. Oui.", "segment": 0}


class TestLabelledFinalEdges:
    async def test_empty_utterances_give_the_whole_final(self):
        stream, ch = await bare_stream(diarize=True)
        await stream._process_result({**FINAL, "utterances": []})
        got = emitted_finals(ch)
        assert [(f.speaker_id, f.text) for f in got] == [(None, "Bonjour. Oui.")]

    async def test_no_shown_text_at_all_gives_the_whole_final(self):
        stream, ch = await bare_stream(diarize=True)
        await stream._process_result(
            {
                **FINAL,
                "utterances": [{"speaker": "S1", "first_word": 0, "last_word": 1, "text": "x"}],
            }
        )
        assert [f.text for f in emitted_finals(ch)] == ["Bonjour. Oui."]

    @pytest.mark.parametrize(
        "utterances",
        [
            "S1",
            [1],
            [{"speaker": 1, "formatted_text": "Bonjour."}],
            [{"speaker": "S1", "formatted_text": 3}],
        ],
    )
    async def test_unreadable_labels_never_lose_the_final(self, utterances, caplog):
        stream, ch = await bare_stream(diarize=True)
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            await stream._process_result({**FINAL, "utterances": utterances})
            await stream._process_result({**FINAL, "utterances": utterances})
        assert [f.text for f in emitted_finals(ch)] == ["Bonjour. Oui."] * 2
        assert len([m for m in plugin_warnings(caplog) if "cannot read" in m]) == 1

    async def test_null_speaker_is_none(self):
        stream, ch = await bare_stream(diarize=True)
        await stream._process_result(
            {
                **FINAL,
                "utterances": [
                    {"speaker": "S1", "start": 0.5, "end": 1, "formatted_text": "Bonjour."},
                    {"speaker": None, "start": 1, "end": 1.4, "formatted_text": "Oui."},
                ],
            }
        )
        got = emitted_finals(ch)
        assert [(f.speaker_id, f.text, f.start_time, f.end_time) for f in got] == [
            ("S1", "Bonjour.", 0.5, 1.0),
            (None, "Oui.", 1.0, 1.4),
        ]

    async def test_times_take_livekits_start_time_offset(self):
        stream, ch = await bare_stream(diarize=True)
        stream.start_time_offset = 7.5
        await stream._process_result(
            {
                **FINAL,
                "utterances": [{"speaker": "S2", "start": 0.5, "end": 1, "formatted_text": "Oui."}],
            }
        )
        (got,) = emitted_finals(ch)
        assert (got.start_time, got.end_time) == (8.0, 8.5)

    async def test_off_ignores_diarization_messages(self):
        stream, _ = await bare_stream()
        await stream._process_result(
            {"type": "diarization", "status": "on", "diarize_session": "x"}
        )
        assert stream._diarization_status is None
        assert stream._diarize_session is None

    async def test_unanswered_request_is_warned_once(self, caplog, monkeypatch):
        monkeypatch.setattr(stream_module, "DIARIZE_LABEL_WAIT_SECONDS", 0.0)
        stream, ch = await bare_stream(diarize=True)
        stream._diarize_asked_at = 0.0
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            await stream._process_result(FINAL)
            await stream._process_result(FINAL)
        assert len([m for m in plugin_warnings(caplog) if "did not answer" in m]) == 1
        assert [f.speaker_id for f in emitted_finals(ch)] == [None, None]
        assert stream._labels_on is False

    async def test_done_and_speakers_are_not_unknown_types(self, caplog):
        stream, _ = await bare_stream(diarize=True)
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            await stream._process_result({"type": "done"})
            await stream._process_result({"type": "speakers", "segment": 0, "utterances": []})
        assert plugin_warnings(caplog) == []


@pytest.mark.integration
@pytest.mark.parametrize(
    "example",
    ["follow", "with-transcript", "without", "overlap", "max-speakers", "invalid", "stopped"],
)
async def test_every_single_connection_example_replays_cleanly(example, caplog):
    """Labels on, against each recorded session: the text of every final
    arrives (whole or as turns), and no message is an unknown type."""
    script = load_contract_example(example)
    expected = [
        line["message"]["text"].strip()
        for line in script[0]
        if line["from"] == "api"
        and line.get("message", {}).get("type") == "final"
        and line["message"]["text"].strip()
    ]
    server = await start_server(script)
    try:
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            events = await run_session(server, 50.0, diarize=True)
    finally:
        await server.stop()
    got = finals(events)
    joined = " ".join(f.text for f in got)
    assert joined == " ".join(expected)
    assert not any("unknown message type" in m for m in plugin_warnings(caplog))


def _head_and_labelled_finals(example="with-transcript"):
    """The config line and the "on" answer of an example, and its labelled finals."""
    script = load_contract_example(example)[0]
    head = [line for line in script if line["from"] == "client" and "message" in line] + [
        line
        for line in script
        if line["from"] == "api" and line.get("message", {}).get("type") == "diarization"
    ]
    labelled = [
        line
        for line in script
        if line["from"] == "api"
        and line.get("message", {}).get("type") == "final"
        and line["message"].get("text")
    ]
    return head, labelled


@pytest.mark.integration
@pytest.mark.parametrize("diarize", [False, True])
async def test_done_ack_ahead_of_the_last_final_does_not_cut_it(diarize):
    """'Done!' that outruns the engine's last final (a loaded pod), on an
    engine that never closes: the final still arrives, labels on or off."""
    head, labelled = _head_and_labelled_finals()
    tail = [
        {"conn": 1, "at": 0, "from": "client", "text": "Done"},
        {"conn": 1, "at": 0.0, "from": "api", "text": "Done!"},
        {**labelled[0], "at": 0.3},
    ]
    server = await start_server([head + tail], replay_time_scale=1.0)
    try:
        events = await run_session(server, 2.0, diarize=diarize)
    finally:
        await server.stop()
    expected = (
        [(s, t) for s, t, _, _ in EXPECTED_TURNS[:2]]
        if diarize
        else [(None, labelled[0]["message"]["text"].strip())]
    )
    assert [(f.speaker_id, f.text) for f in finals(events)] == expected


@pytest.mark.integration
async def test_labelled_final_after_a_redial_is_on_the_stream_clock():
    """Labels with the finals on both sides of a cut: the second connection's
    turns are labelled, with livekit's start_time_offset added to their
    connection-relative times."""
    script = load_contract_example("with-transcript")[0]
    cut_at = next(
        i
        for i, line in enumerate(script)
        if line["from"] == "client" and line.get("audio", {}).get("to") == 7
    )
    conn1 = script[: cut_at + 1] + [{"conn": 1, "at": 7.5, "from": "client", "close": 1006}]
    server = await start_server([conn1, script])
    stt = make_stt(server, diarize=True, stride_overlap_ms=0)
    try:
        stream = stt.stream(
            conn_options=APIConnectOptions(max_retry=2, retry_interval=0.1, timeout=10)
        )
        task = asyncio.ensure_future(collect(stream))
        for frame in frames(7.5):
            stream.push_frame(frame)
        for _ in range(200):
            if server.connections_count >= 2:
                break
            await asyncio.sleep(0.05)
        assert server.connections_count == 2
        for frame in frames(14.3, start=7.5):
            stream.push_frame(frame)
        stream.end_input()
        events = await task
    finally:
        await stt.aclose()
        await server.stop()
    got = finals(events)
    assert [f.speaker_id for f in got] == ["S1", "S2", "S1", "S2", "S1", "S2"]
    # Each connection's times start at 0; the plugin adds livekit's
    # start_time_offset as it stood, which livekit moves on a retry (by wall
    # clock: for this burst of input it is not the audio duration). First
    # connection: no offset yet. Second: the moved one, which is not ~0.
    for f, (_, _, start, end) in zip(got[:2], EXPECTED_TURNS[:2], strict=True):
        assert f.start_time == pytest.approx(start, abs=0.05)
        assert f.end_time == pytest.approx(end, abs=0.05)
    offset = stream.start_time_offset
    assert abs(offset) > 0.1
    for f, (_, _, start, end) in zip(got[2:], EXPECTED_TURNS, strict=True):
        assert f.start_time == pytest.approx(start + offset, abs=0.05)
        assert f.end_time == pytest.approx(end + offset, abs=0.05)
    assert server.client_messages[1][1]["config"]["diarize_session"] == (
        "PyuMHn1KTmucDxorPE1eb2fiG2U0A65Kt6k-irFg49c"
    )


class TestLabelEdgesAfterReview:
    @pytest.mark.parametrize(
        "times",
        [
            {"start": float("nan"), "end": 1.0},
            {"start": 0.5, "end": float("inf")},
            {"start": 0.5},
            {"start": 1.0, "end": 0.5},
        ],
    )
    async def test_bad_times_give_none_of_them(self, times):
        stream, ch = await bare_stream(diarize=True)
        await stream._process_result(
            {**FINAL, "utterances": [{"speaker": "S1", "formatted_text": "Bonjour. Oui.", **times}]}
        )
        (got,) = emitted_finals(ch)
        assert (got.speaker_id, got.start_time, got.end_time) == ("S1", 0.0, 0.0)

    async def test_restarted_follow_answer_is_still_warned(self, caplog):
        stream, _ = await bare_stream(diarize=True)
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            await stream._process_result(
                {
                    "type": "diarization",
                    "status": "on",
                    "diarize_delivery": "follow",
                    "restarted": True,
                }
            )
        assert any("not delivered with the finals" in m for m in plugin_warnings(caplog))
        assert stream._labels_on is False

    async def test_with_finals_answer_turns_labels_on(self):
        stream, _ = await bare_stream(diarize=True)
        await stream._process_result(
            {"type": "diarization", "status": "on", "diarize_delivery": "with_transcript"}
        )
        assert stream._labels_on is True
        await stream._process_result({"type": "diarization", "status": "off", "reason": "stopped"})
        assert stream._labels_on is False
