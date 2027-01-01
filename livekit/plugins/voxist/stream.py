"""VoxistSTTStream - Streaming recognition interface.

One WebSocket per stream, matching the gateway's protocol:

- The socket is dialed by this stream, for this stream, with the language in
  the URL. There is nothing to renegotiate and no window where audio can meet
  the wrong engine.
- flush() marks the end of a SEGMENT. The engine does its own endpointing and
  emits a final per silence-delimited segment on the same socket (the gateway
  threads context across finals - they are the normal flow, not a special
  case). No "Done" is sent at segment boundaries.
- end_input() ends the SESSION: "Done" is written once and the engine
  flushes. What the SERVER does next is engine-specific, and assuming
  otherwise cost 5s of dead air at the end of every turn on the engine the
  platform is migrating to:
    * the gateway only forwards "Done" to the engine and then waits for the
      ENGINE to close ("Forward Done to Banafo and let it close when ready",
      simple-websocket-proxy.gateway.ts:1360). It closes the CLIENT socket
      from its upstream-close handler (gateway.ts:948-973), so the client
      sees a close only if the engine closes.
    * legacy Banafo closes once it has flushed, so the client close does
      arrive and is an expected terminator, not a failure.
    * Kroko does NOT close: it sends its final and holds the socket open
      ("kroko engine keeps the socket open; prod banafo closes it",
      asr-all/kroko/bench/asr_bench.py:79). Staging routes the primary
      languages to Kroko and production Swedish is already Kroko, so this is
      a live path, not a hypothesis.
  The plugin therefore ends the exchange on the close, on the API's own
  {"type": "done"}, or, on an engine that keeps the socket open, on its
  "Done!" after a post-"Done" final plus a short quiet
  (_await_engine_finalization). A close is ONE acceptable ending, not the
  definition of a healthy one.
- Retrying is owned by livekit: RecognizeStream._main_task already retries
  _run() up to conn_options.max_retry with proper error events. _run therefore
  performs exactly ONE attempt and raises APIConnectionError on interruption.
  An earlier design wrapped its own reconnect loop inside the framework's,
  and every retry-budget bug in this plugin's history lived in that
  duplication.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import time
from collections import deque
from collections.abc import Awaitable, Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import aiohttp
import numpy as np

# Required, not optional: a fallback shim here once silently disabled BCP-47
# normalization on older livekit-agents. The dependency floor guarantees the
# import, and failing loudly beats diverging quietly.
from livekit.agents import APIConnectionError, LanguageCode, utils
from livekit.agents.stt import (
    RecognitionUsage,
    RecognizeStream,
    SpeechData,
    SpeechEvent,
    SpeechEventType,
)

from livekit import rtc  # type: ignore[attr-defined]

from ._wait import wait_for
from .audio_clock import AudioClock
from .audio_processor import (
    MAX_FRAME_SIZE_BYTES,
    MIN_FRAME_SIZE_BYTES,
    AudioProcessor,
)
from .close_codes import (
    IDLE,
    close_of,
    describe_close,
    final_error,
    is_busy,
    is_close,
    redial_pause,
    retry_message,
    why_closed,
)
from .exceptions import ConnectionError as VoxistConnectionError
from .exceptions import TranscriptLostError
from .log import logger
from .models import DIARIZE_DELIVERY, DIARIZE_LABEL_WAIT_SECONDS

if TYPE_CHECKING:
    from .stt import VoxistSTT


@dataclass(frozen=True)
class _SessionOutcome:
    """
    The complete set of facts the completion gate decides on.

    Three review rounds found the same bug - a clean, successful session
    reported after the whole transcript was lost - because the
    success/failure decision lived in the CALLERS of the completion path,
    one guard per entry point, and every round found another entry point
    with no guard. This record exists so the decision has exactly one home:
    _run states what happened, _finish_session decides what it means.

    Attributes:
        delivered_final: A FINAL_TRANSCRIPT reached the caller for the audio
            this verdict is accountable for.
        delivered_interim: An INTERIM_TRANSCRIPT reached the caller (only
            true when interim_results is enabled - the event must have
            actually been emitted, not merely received).
        unrecoverable_audio: Real caller audio was consumed for this
            verdict's scope. Streamed audio can never be replayed, so if
            nothing was delivered for it, no retry can change the outcome.
        concluded: The exchange ended the way the protocol says it should -
            the engine answered after "Done" and went idle, or the server
            closed the socket after "Done" (which of the two happens is
            engine-specific; see the module docstring) - or there was never
            anything to exchange. False means the ending was imposed on us:
            a drain that timed out with the engine mute, or an earlier
            attempt that died.
        engine_reported_empty: The ASR engine answered for the audio THIS
            verdict is accountable for, and everything it returned was
            EMPTY - at least one transcript frame arrived and not one of them
            carried text. That is the engine saying "I processed this audio
            and found nothing to transcribe", which is a legitimately empty
            transcript rather than a lost one: the difference between a
            participant on an open mic saying nothing recognizable and an
            engine that crashed without answering.

            Deliberately narrower than "a transcript frame arrived". An
            engine that produced TEXT which never reached the caller - a
            partial with interim_results disabled, and then no final - has
            LOST a transcript, not reported an empty one, and crediting it
            here turned that loss into a clean success.

            Defaults to False so any caller that does not state the fact gets
            the conservative reading: no acknowledgement, so an empty result
            is treated as loss.
        audio_was_dropped: Frames were discarded to bound the input backlog,
            so the engine was never sent part of the caller's audio.

            This is the one loss the engine cannot possibly report on, and it
            invalidates its empty verdict: "I found nothing" is only a verdict
            on what it RECEIVED. Without this fact the gate accepted that
            verdict for the whole session, so audio the plugin itself threw
            away was logged as "an empty session, not a lost one" - the
            completion gate exists to stop exactly that reading, and it was
            reaching it on self-inflicted loss.

            Defaults to False so a caller that omits it gets the reading that
            does not silently excuse loss.
        engine_answered: At least one FINAL arrived on this attempt's
            socket - the engine demonstrably worked, whatever happened at
            the tail. Distinguishes an ambiguous ending from an engine that
            never answered anything.
        unreadable_text_seen: A transcript frame's "text" was present but
            non-string at some point this session (protocol drift). MESSAGE-
            ONLY by contract: it enriches the terminal error's prose so
            on-call chases the schema change instead of a wedge, and no
            decision branch may read it - the DECIDING fact for drift is
            undelivered_text_seen, which it feeds.
        undelivered_text_seen: Text this session is KNOWN to have lost, by
            either route: a transcript frame carried readable text and
            nothing was ever delivered to the caller, OR a frame's text was
            present but unreadable (drift) - the second route holds even
            when other content WAS delivered, so this field and
            delivered_final are not mutually exclusive. That
            conjunction is a KNOWN loss, not an ambiguous tail - it bars both
            the clean-empty certificate and the middle verdict. The first
            version of this fact was "text was seen" alone, which failed in
            both directions at once: text DELIVERED by an earlier attempt
            barred a healthy retry from the middle tier (fatal instead of
            warn-complete), while text seen-and-lost barred only the middle
            tier and the clean certificate never looked, so the loss was
            certified clean one tier up. Seen-minus-delivered is the loss;
            neither half alone is.
        unanswered_tail_seconds: How much caller audio (at the wire rate)
            had been sent since the engine's last transcript when the
            attempt ended. The gate's middle verdict is bounded by it: below
            WEDGE_FATAL_UNANSWERED_SECONDS the same number is produced by a
            loaded pod's stretched cadence and by a wedge that ate a short
            utterance, so the session completes with a possible-loss
            warning naming this figure instead of gambling on a binary.
        trailing_segment_unfinalized: The engine opened a numbered segment it
            never finalized, so a trailing utterance is missing.

            Measured, not guessed. The engine increments a `segment` field per
            utterance (verified live: 12s of French produced segments 0/1/2),
            which is the only evidence available - the protocol has no
            end-of-stream marker and the engine does not close its socket. It
            makes the difference between "a trailing transcript MAY have been
            lost", which was all the gate could once say, and knowing.
        detail: Human-readable description of how the attempt ended, used
            verbatim in the log or error message the verdict produces.
    """

    delivered_final: bool
    delivered_interim: bool
    unrecoverable_audio: bool
    concluded: bool
    detail: str
    audio_was_dropped: bool = False
    engine_reported_empty: bool = False
    trailing_segment_unfinalized: bool = False
    engine_answered: bool = False
    undelivered_text_seen: bool = False
    unreadable_text_seen: bool = False
    unanswered_tail_seconds: float = 0.0


def _frame_seconds(frame: rtc.AudioFrame) -> float:
    """
    Duration of one caller frame, or 0.0 if it cannot be determined.

    Reads the frame's own rate rather than assuming the wire rate: the caller
    may push 48kHz, which livekit resamples on the way in, and the backlog
    bound is about how much of the CALLER's audio is waiting.
    """
    rate = getattr(frame, "sample_rate", 0) or 0
    samples = getattr(frame, "samples_per_channel", 0) or 0
    if rate <= 0 or samples <= 0:
        return 0.0
    return samples / rate


def _reason_suffix(value: object) -> str:
    """The gateway's short machine reason (e.g. "too_late"), if it is one."""
    if isinstance(value, str) and 0 < len(value) <= 40 and value.isidentifier():
        return f" reason={value}"
    return ""


def _number(value: object) -> float | None:
    """A real number from a gateway field, or None (bool is not a number)."""
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    ):
        return float(value)
    return None


@dataclass(frozen=True)
class _SpeakerTurn:
    """One speaker turn of a labelled final: what one FINAL_TRANSCRIPT carries."""

    speaker: str | None
    text: str
    start: float | None
    end: float | None


def _count(value: object) -> str:
    """A count from a gateway field that may be a number or a list; never its content."""
    if isinstance(value, bool):
        return "n/a"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, list):
        return str(len(value))
    return "n/a"


class VoxistSTTStream(RecognizeStream):
    """
    Streaming interface for Voxist ASR.

    Event Flow:
        1. START_OF_SPEECH (when first text detected)
        2. INTERIM_TRANSCRIPT (partial results, if enabled)
        3. FINAL_TRANSCRIPT (one per silence-delimited segment)
        4. END_OF_SPEECH (after each final; the next text starts again at 1)

    Example:
        stream = stt.stream(language="fr-medical")

        for frame in audio_frames:
            stream.push_frame(frame)
        stream.end_input()

        async for event in stream:
            if event.type == SpeechEventType.FINAL_TRANSCRIPT:
                print(event.alternatives[0].text)
    """

    # Backpressure is owned entirely by aiohttp: `await ws.send_bytes()` drains
    # while the transport is paused, and the transport decides when to pause
    # using its own limits. Those limits differ per transport - 64KB for a
    # plain socket, 512KB for asyncio's SSL transport - so the plugin does NOT
    # compare the buffer against thresholds of its own. An earlier version did,
    # with marks calibrated for a plain socket; over wss:// the low mark sat
    # below the level the SSL layer relieves to, making the release condition
    # unreachable and throttling the stream to one chunk per timeout.
    #
    # What the plugin guarantees instead, independent of transport type:
    #   1. no send blocks longer than SEND_TIMEOUT_SECONDS,
    #   2. the input backlog is bounded by MAX_INPUT_BACKLOG_SECONDS.

    # A send that cannot complete in this long means the uplink is stalled.
    SEND_TIMEOUT_SECONDS = 5.0

    # BACKSTOP bound on the post-"Done" drain: how long to keep receiving
    # without an answer. It is not the normal end-of-turn wait, which ends on
    # the API's end of session or on a close (see
    # _await_engine_finalization). It is also the ONLY receive-side timeout:
    # during streaming, transport death is detected by aiohttp's heartbeat, so
    # long user silences cannot false-trigger it. 5s because: (a) it must be >=
    # SEND_TIMEOUT_SECONDS - a server that was still ACKing our sends
    # deserves at least as long to flush its finals as a single send was
    # given; (b) the old 2s bound was arguably too tight for a slow final on
    # a loaded engine; (c) every second here is dead air at end of turn when
    # the server has wedged, so a 30s bound (briefly shipped) meant half a
    # minute of silence reported as success.
    #
    # Counted from the engine's last answer, so that a server still sending text
    # is not cut off; SESSION_DRAIN_MAX_SECONDS bounds the whole wait.
    SESSION_DRAIN_TIMEOUT_SECONDS = 5.0
    SESSION_DRAIN_MAX_SECONDS = 30.0

    # How long the drain waits after the engine's "Done!" and its last answer
    # on a socket that stays open. The API closes it; an engine reached
    # directly (Kroko) never does, and without this every such session would
    # end in SESSION_DRAIN_TIMEOUT_SECONDS of dead air.
    #
    # Quiet alone ends nothing: a tail with two segments gives two finals, as
    # far apart as the engine takes to decode the second. It once ran
    # from the first of them, without "Done!", and cut the second off.
    POST_FINAL_IDLE_SECONDS = 0.5

    # Poll period of the drain loop. The drain has to notice two things: the
    # receive task ending (a close) and a transcript arriving. Only the first
    # is awaitable from here - the receive path is deliberately free of drain
    # bookkeeping - so the second is polled off the timestamp
    # _note_engine_progress already maintains. 50ms adds at most 50ms to the
    # end of a turn and costs ~10 wakeups per session.
    DRAIN_POLL_INTERVAL_SECONDS = 0.05

    # Default silence synthesized at a segment boundary (flush()) to force
    # engine endpointing; see _on_segment_end. VoxistSTT(flush_silence_seconds=)
    # sets it per plugin: the 32-L streaming models need about 1.2 s of audio
    # past the speech to finalize, not the ~300ms this default was sized for.
    SEGMENT_SILENCE_SECONDS = 0.4

    # The wire format is always 16kHz Int16 mono; the AudioProcessor
    # resamples caller audio to this rate.
    WIRE_SAMPLE_RATE = 16000

    # Rate limit for the audio-drop warning. The drop condition persists for
    # the whole overload, and the send loop runs per 10ms frame, so an
    # unlimited warning would emit ~100 lines/second per stream.
    DROP_LOG_INTERVAL_SECONDS = 5.0

    # OOM backstop on the input channel, expressed as DURATION of unsent
    # audio. livekit's channel is unbounded and push_frame() never blocks, so
    # without a ceiling a slow uplink grows the backlog until the process is
    # killed. This is the ONLY thing the bound is for.
    #
    # It is deliberately generous and deliberately dumb. Three previous
    # versions each tried to tell "a burst that will drain" (a batch caller,
    # do not drop) from "a producer outpacing the uplink" (live overload, do
    # drop), and all three were wrong because that intent is not observable
    # from this side of the channel:
    #
    #   - depth alone discarded ~83% of a batch caller's file;
    #   - comparing successive depths removed the bound entirely, because the
    #     send loop pops before the check and rarely yields, so the depth
    #     always fell by one and the predicate read its own drop as draining
    #     (measured peak depth 9928 against a nominal 1000);
    #   - `not _input_ch.closed` discarded a batch caller's file again for any
    #     ASYNC producer, since the channel is only closed in the same task
    #     step for a synchronous push loop - and it also dropped the backlog
    #     that accumulates while the dialer is parked in the rate limiter.
    #
    # So no inference. A generous absolute ceiling, and above it frames are
    # dropped, unconditionally and loudly.
    #
    # Why a live conversation cannot reach it: every send either completes
    # within SEND_TIMEOUT_SECONDS or raises, so a genuinely STALLED uplink
    # ends the attempt long before two minutes of audio accumulates. Only an
    # uplink that keeps succeeding while running slower than real time can
    # walk the backlog up, and two minutes of that is already far past the
    # point where a transcript would be useful.
    #
    # The accepted cost: a caller that hands us more than this in one burst
    # loses the excess. livekit's own pipeline pushes in real time and never
    # approaches it; the exposed case is bulk/file transcription, which should
    # push incrementally.
    MAX_INPUT_BACKLOG_SECONDS = 120.0

    # Mid-session liveness bound, measured in AUDIO DELIVERED, not wall
    # time. aiohttp's heartbeat only detects transport death; the gateway's
    # WS layer keeps answering pings even when the engine behind it has
    # wedged, so a mute-but-connected server used to mean silent
    # zero-transcripts until end_input. Two conditions must BOTH hold before
    # the attempt is abandoned (see _check_server_liveness): this many
    # seconds' worth of SPEECH-BEARING audio has been written since the
    # engine last returned a transcript, AND this much wall time has passed
    # since then. Either alone produced false positives that cost far more
    # than the detector saves.
    STALL_DETECTION_SECONDS = 30.0

    # For the empty-result exemption: how much caller audio the engine may
    # have left unanswered at session end while still being believed "it
    # processed everything and found nothing". Calibrated against the
    # measured cadence (a transcript roughly every 0.67s even on silence):
    # 1s is well over one cadence period of slack, and it is deliberately
    # TIGHT because a VAD-gated caller sends only speech - a wedge that ate
    # a 2s utterance leaves 2s of bytes in the counter, and a 3s allowance
    # (briefly shipped) certified exactly that loss as a clean empty
    # session. Sessions that exceed this for innocent reasons (burst
    # draining) are rescued by the wall-clock gap below, not by widening
    # this. Residual, stated: a lost trailing utterance SHORTER than this
    # in an otherwise all-empty session is still certifiable - the same
    # order of ambiguity as the documented malformed-text case.
    EMPTY_VERDICT_MAX_UNANSWERED_SECONDS = 1.0

    # The boundary between "ambiguous tail, complete loudly" and "the engine
    # demonstrably stopped, fail". Below this much unanswered trailing audio
    # the same signature is produced by a healthy quiet session on a loaded
    # pod (whose cadence stretches with load) and by a wedge that ate a
    # short utterance - genuinely indistinguishable from this side of the
    # wire, so the session COMPLETES with an explicit possible-loss warning
    # rather than gambling between a false fatal and a false clean. Above
    # it, no plausible pod load explains the silence and the honest verdict
    # is the terminal error. 10s is ~15 cadence periods.
    WEDGE_FATAL_UNANSWERED_SECONDS = 10.0

    # Bound on ws.close() during teardown. aiohttp waits up to its ws_close
    # default of 10s for the peer's close ACK - dead air a wedged server
    # does not deserve, right after the 5s drain bound was tightened for the
    # same reason. Failed attempts abort the transport outright; even the
    # polite close on the clean path is bounded by this.
    CLOSE_TIMEOUT_SECONDS = 1.0

    # Seconds of audio between two usage events.
    USAGE_REPORT_SECONDS = 5.0

    # How often _wait_to_redial looks at the input while it holds a dial.
    REDIAL_POLL_SECONDS = 0.05

    def __init__(
        self,
        *,
        stt: VoxistSTT,
        config: dict,
        language: str,
        conn_options,
        enable_metrics: bool = True,
    ):
        """
        Initialize streaming recognition session.

        Args:
            stt: Parent VoxistSTT instance (owns the dialer and HTTP session)
            config: Configuration dictionary
            language: Language code for this stream
            conn_options: LiveKit connection options
            enable_metrics: Whether to emit metrics events
        """
        self._closing = False

        # Before super().__init__, which starts the session: settings that are
        # refused here must not leave one running. livekit resamples to the
        # wire rate, with a filter, so the processor only cuts chunks.
        self._audio_processor = AudioProcessor(
            sample_rate=self.WIRE_SAMPLE_RATE,
            chunk_duration_ms=config["chunk_duration_ms"],
            stride_overlap_ms=config["stride_overlap_ms"],
            target_sample_rate=self.WIRE_SAMPLE_RATE,
            preserve_short_frames=config.get("preserve_short_frames", True),
        )

        super().__init__(
            stt=stt,
            conn_options=conn_options,
            sample_rate=self.WIRE_SAMPLE_RATE,
        )

        self._voxist_stt = stt
        self._config = config
        self._language = language
        # Language reported on emitted SpeechData. livekit normalizes this to
        # BCP-47, which uppercases the subtag: "fr-medical" is emitted as
        # "fr-MEDICAL". The engine language matches by construction: this
        # stream's socket is dialed with self._language in the URL.
        self._speech_language = LanguageCode(language)
        self._enable_metrics = enable_metrics

        self._session_id = utils.shortuuid()
        self._speaking = False
        self._ws: aiohttp.ClientWebSocketResponse | None = None

        # ------------------------------------------------------------------
        # State scope matters here, and getting it wrong has shipped bugs:
        # _run() may execute several times on one stream (livekit's
        # _main_task retries it), so every flag is explicitly either
        #
        # per-SESSION - describes the stream's whole lifetime and is NEVER
        # reset by a retry:
        #   _session_complete  the exchange finished; retries are no-ops
        #   _audio_consumed    audio CARRYING SIGNAL left the input channel
        #                      (on ANY attempt) - it can never be replayed.
        #                      Pure silence does not count: see
        #                      _carries_signal.
        #   _final_received    at least one FINAL_TRANSCRIPT was emitted
        #                      (read through _final_delivered_in_session, so
        #                      the scope is legible where it is USED)
        #   _interim_delivered_before_this_attempt
        #                      at least one INTERIM_TRANSCRIPT was emitted by
        #                      an EARLIER attempt; folded in at the top of
        #                      _run and combined with this attempt's flag by
        #                      _interim_delivered_in_session. It exists
        #                      because there was no session-scoped interim
        #                      flag at all: _outcome's session branch read the
        #                      session flag for finals but the PER-ATTEMPT one
        #                      for interims, and that flag is cleared at the
        #                      top of every _run - so "only interims were
        #                      delivered -> complete" was unreachable on any
        #                      verdict rendered by a retry, and a session
        #                      whose text had already reached the caller as
        #                      interims died with a terminal
        #                      TranscriptLostError instead.
        #   _speaking          START_OF_SPEECH was emitted without its
        #                      matching END_OF_SPEECH yet
        #   _sentinel_probe_failed  log-once latch for a livekit-version
        #                      incompatibility (see
        #                      _pending_input_only_sentinels)
        #   _dropped_frames / _last_drop_log   loss accounting for the caller
        #
        # per-ATTEMPT - describes one _run() and is reset at the top of each
        # attempt (a stale True from a failed attempt once disabled both the
        # "server closed before end of input" and the "connection lost
        # before Done" guards on the next attempt):
        #   _done_sent               "Done" was written on THIS socket
        #   _transport_lookup_failed log-once latch for THIS socket
        #   _final_received_this_attempt / _interim_received_this_attempt
        #                            what THIS attempt delivered.
        #   _real_audio_this_attempt audio carrying signal was consumed by
        #                            THIS attempt. Together with the two
        #                            flags above this decides whether the
        #                            attempt is judged on its own delivery
        #                            or on the session's (see _outcome):
        #                            an attempt that shipped only silence
        #                            owes nothing and can lose nothing.
        #   _bytes_sent_since_progress caller-audio bytes written to THIS
        #                            socket since the ASR engine last
        #                            returned a transcript frame (stall
        #                            detection, see STALL_DETECTION_SECONDS).
        #                            "Progress" is deliberately narrower than
        #                            "any frame": see _note_engine_progress.
        #   _last_progress_at        monotonic time of the last transcript
        #                            frame on THIS socket, for the stall
        #                            report; None until one arrives
        # ------------------------------------------------------------------
        self._done_sent = False
        # The engine's own "Done!" acknowledgement arrived on this socket.
        # Set by the receive task, read by the drain as a positive terminator.
        self._engine_acked_done = False
        # When that "Done!" came (monotonic), for the labelled drain's quiet.
        self._engine_acked_done_at: float | None = None
        self._session_complete = False
        self._audio_consumed = False
        self._final_received = False
        # A transcript frame carried text at ANY point this session. Session
        # scope on purpose; see the latch in _process_result.
        self._text_seen_in_session = False
        # A text-bearing segment was left unfinalized by SOME attempt this
        # session. Latched at the per-attempt reset, because the reset
        # destroys the per-attempt segment evidence - and destroying it let
        # an A-delivered-B-lost retry certify B's known loss as a clean
        # empty session (A's delivery zeroed the undelivered-text bar, the
        # reset zeroed the segment bar).
        self._unfinalized_text_in_session = False
        # A transcript's "text" was present but unreadable (non-string) at
        # any point this session. Its content is lost by definition; see the
        # latch in _process_result.
        self._unreadable_text_seen_in_session = False
        self._interim_delivered_before_this_attempt = False
        self._final_received_this_attempt = False
        self._interim_received_this_attempt = False
        self._real_audio_this_attempt = False
        self._bytes_sent_since_progress = 0
        self._last_progress_at: float | None = None
        # Restricted to finals; the post-Done drain's terminator. Separate
        # from _last_progress_at because liveness counts any transcript but
        # finalization only counts a final.
        self._last_final_at: float | None = None
        # Count of finals on THIS socket. The drain detects a post-Done final
        # by comparing counts, never timestamps - see _await_engine_finalization.
        self._finals_count_this_attempt = 0
        # When a transcript last CARRIED TEXT on this socket; the drain's
        # quiet check reads this, so cadence noise cannot deny the quiet.
        self._last_text_transcript_at: float | None = None
        # Highest engine segment number seen on a TEXT-bearing partial / on
        # any final. Their difference is the only available evidence of a
        # lost trailing utterance; see _note_segment. Reset in _run's
        # per-attempt block - genuinely there, this comment once claimed a
        # reset that did not exist.
        self._open_segment: int | None = None
        self._finalized_segment: int | None = None
        # Backlog-bound state. The snapshot pair is SESSION-scoped (taken by
        # the first send task, pops accumulate across attempts - see
        # _send_audio_task for why per-attempt re-snapshotting unbounded the
        # ceiling); the duration window is re-cleared per attempt.
        self._pre_drain_items = 0
        self._pre_drain_snapshot_taken = False
        self._items_popped = 0
        self._frame_durations: deque[float] = deque(maxlen=50)
        # Fallback origin for the stall detector's wall-clock floor while no
        # transcript has arrived yet. Reset per attempt, like the pair above.
        self._attempt_started_at = time.monotonic()

        # Latch so an unreachable transport is reported once, not per chunk
        self._transport_lookup_failed = False
        # Latch so a livekit-version incompatibility in the input-channel
        # probe is reported once per stream, not once per flush sentinel
        self._sentinel_probe_failed = False
        # Count of frames dropped to keep the input backlog bounded, and when
        # that was last reported. None means "not yet" - monotonic() has an
        # arbitrary epoch, so 0.0 is not a usable sentinel on a fresh host.
        self._dropped_frames = 0
        self._last_drop_log: float | None = None

        # The server's close: (code, text) of the current attempt, and what it
        # means for the next dial (see close_codes.py and _wait_to_redial).
        self._server_close: tuple[int | None, str | None] | None = None
        self._busy_in_a_row = 0
        self._last_failure = ""
        # The last failed attempt that sent speech got no answer for it. What
        # earlier ones delivered must not hide that, should the input end
        # before the next one.
        self._last_speech_unanswered = False
        # Per ATTEMPT: finals that carried text.
        self._text_finals_this_attempt = 0
        # Per ATTEMPT: the API's JSON end of session arrived after our Done.
        self._api_sent_done = False
        # Per ATTEMPT: the engine's clock against the caller's audio.
        self._audio_clock = self._new_audio_clock()
        # Seconds of the caller's audio not yet reported in a usage event.
        self._unreported_seconds = 0.0
        self._redial_at = 0.0
        self._redial_needs_audio = False

        # Speaker labels (asr-all docs/contracts/speaker-labels/live-ws.md).
        # Off unless VoxistSTT(diarize=True); while off, none of this state is
        # read and the session is exactly what it was before labels existed.
        self._diarize = bool(config.get("diarize", False))
        # SESSION scope: the diarize_session of the API's last "on" answer,
        # sent again on every redial so the speaker numbers go on. Never
        # logged: it lets the same account resume the labelling session.
        self._diarize_session: str | None = None
        # Log-once latch for a labelled final the plugin cannot read.
        self._unreadable_labels_seen = False
        # Per ATTEMPT, reset in _run: the API answers once per connection.
        #   _diarization_status  "on", "off", or None before any answer
        #   _diarize_asked_at    when the request went out on this socket
        #   _diarize_unanswered_warned  log-once latch, see _note_labels_unanswered
        self._diarization_status: str | None = None
        self._diarize_with_finals = False
        self._diarize_asked_at: float | None = None
        self._diarize_unanswered_warned = False

        logger.debug(
            f"Stream {self._session_id} created: "
            f"language={language}, sample_rate={config['sample_rate']}, "
            f"chunk_duration_ms={config['chunk_duration_ms']}"
        )

    async def _run(self) -> None:
        """
        One attempt at the session. Retries belong to the framework.

        Every exit from an attempt - clean or not - passes through exactly
        one of two structures: the completion gate (_finish_session, which
        owns the success/failure verdict) or an exception. Nothing outside
        the gate decides "this session succeeded". Three review rounds each
        found a NEW branch that reached the completion path without checking
        whether anything had actually been transcribed, so the check moved
        into the path itself.

        Raises:
            APIConnectionError: The session was interrupted (dial failure,
                stalled send, mid-session server stall, server close before
                end of input), or the exchange never concluded on a session
                that lost nothing (a retry may still succeed). livekit's
                _main_task catches this, emits a recoverable error event, and
                calls _run() again up to conn_options.max_retry.
            TranscriptLostError: The session failed in a way no retry can
                fix - its audio was already consumed and produced no
                transcript. Raised instead of fabricating a clean, empty
                completion. Deliberately NOT an APIError (see the class
                docstring in exceptions.py): _main_task then emits exactly
                one error event (recoverable=False) and terminates the
                stream immediately instead of burning max_retry no-op
                attempts while telling the caller "recoverable" each time.
            AuthenticationError, InsufficientBalanceError, SessionRefusedError:
                The key, the account, its credit or the request was refused.
                Deliberately NOT APIErrors: retrying cannot fix them, so they
                propagate immediately as the true cause.
        """
        if self._session_complete:
            # A previous attempt already finished the exchange; a late error
            # (e.g. during drain) triggered a retry with nothing to recover.
            return

        # Fold what the attempt that just ended DELIVERED into the session
        # ledger before its per-attempt flag is cleared below. Finals need no
        # fold - _process_result sets a session flag for them directly - but
        # interims had no session-scoped flag at all, so every retry erased
        # the fact that text had already reached the caller as interims.
        self._interim_delivered_before_this_attempt = (
            self._interim_delivered_in_session
        )

        # Per-ATTEMPT reset (see the scope comment in __init__). A _done_sent
        # left True by a failed attempt would disable both the "server closed
        # before end of input" guard and the "connection lost before Done"
        # guard for this whole attempt.
        self._done_sent = False
        self._engine_acked_done = False
        self._engine_acked_done_at = None
        self._transport_lookup_failed = False
        self._final_received_this_attempt = False
        self._interim_received_this_attempt = False
        self._real_audio_this_attempt = False
        self._bytes_sent_since_progress = 0
        self._last_progress_at = None
        self._last_final_at = None
        self._finals_count_this_attempt = 0
        self._text_finals_this_attempt = 0
        self._last_text_transcript_at = None
        self._api_sent_done = False
        self._audio_clock = self._new_audio_clock()
        # Before the segment evidence is destroyed for the new socket, any
        # unfinalized TEXT it records becomes a sticky session fact - the
        # evidence dies with the attempt, the loss does not.
        if self._trailing_segment_unfinalized:
            self._unfinalized_text_in_session = True
        # The engine restarts segment numbering at 0 on a NEW socket, so
        # stale maxima from a dead attempt defeat the trailing-loss detector
        # in both directions: a high stale _finalized_segment swallows a real
        # loss, a high stale _open_segment invents one. Round 11 found these
        # two missing from this block while the declaration comment claimed
        # they were here.
        self._open_segment = None
        self._finalized_segment = None
        # NOT stamped here: see the assignment after the dial in _run_attempt.
        self._attempt_started_at = time.monotonic()
        # The label answer belongs to one connection; the diarize_session it
        # carried is session state and survives (see __init__).
        self._diarization_status = None
        self._diarize_with_finals = False
        self._diarize_asked_at = None
        self._diarize_unanswered_warned = False
        self._server_close = None

        try:
            await self._wait_to_redial()
            await self._run_attempt()
        except (TranscriptLostError, APIConnectionError) as failure:
            # A close after "Done" is judged by the gate. When the gate calls
            # it a failure and the close was a refusal, the refusal is the
            # cause to report. Before "Done", _closed_by_server did that.
            refusal = (
                final_error(*self._server_close)
                if self._done_sent and self._server_close
                else None
            )
            if refusal is not None:
                raise refusal from failure
            if isinstance(failure, TranscriptLostError):
                raise
            self._last_failure = str(failure)
            if self._real_audio_this_attempt:
                self._last_speech_unanswered = not (
                    self._final_received_this_attempt
                    or self._interim_received_this_attempt
                    or self._engine_reported_empty_this_attempt
                )
            if not self._input_exhausted():
                raise
            # No attempt can send anything more, so the gate decides now. Until
            # livekit-agents 1.9 its retry led there; since then it fails such
            # a session without a verdict.
            logger.debug(
                f"Stream {self._session_id} failed after its input was used "
                f"up: {failure}"
            )
            if self._real_audio_this_attempt:
                # Judged before another _run clears what this attempt did: the
                # finals of an earlier one must not hide that this turn is lost.
                self._finish_session(
                    self._outcome(concluded=False, detail=self._last_failure)
                )
            else:
                await self._run()
        finally:
            # Structural backstop for END_OF_SPEECH. The gate emits it on
            # every verdict it renders, but an attempt can also end by
            # raising before it ever reaches the gate (dial failure on a
            # retry, a stalled send, a mid-input server close, an outer
            # cancellation). If the stream then dies - retries exhausted, or
            # a non-retryable error - a START_OF_SPEECH already delivered to
            # the caller would never be matched, and downstream turn logic
            # would hold that turn open forever. Idempotent, so the gate
            # having already emitted it costs nothing.
            self._terminate_speaking()
            self._report_usage()

    def _new_audio_clock(self) -> AudioClock:
        return AudioClock(
            sample_rate=self.WIRE_SAMPLE_RATE,
            chunk_samples=self._audio_processor.chunk_samples,
            advance_samples=self._audio_processor.advance_samples,
        )

    def _report_usage(self) -> None:
        """Tell livekit how much of the caller's audio was used since last time."""
        if not self._enable_metrics or self._unreported_seconds <= 0:
            return
        seconds, self._unreported_seconds = self._unreported_seconds, 0.0
        self._event_ch.send_nowait(
            SpeechEvent(
                type=SpeechEventType.RECOGNITION_USAGE,
                request_id=self._session_id,
                recognition_usage=RecognitionUsage(audio_duration=seconds),
            )
        )

    async def aclose(self) -> None:
        """Close this stream at once."""
        self._closing = True
        await super().aclose()

    def _input_exhausted(self) -> bool:
        """The input ended and nothing but sentinels is left in it."""
        return (
            self._input_ch.closed
            and self._probe_pending_input_only_sentinels() is True
        )

    async def _wait_to_redial(self) -> None:
        """
        Hold the next dial for as long as the last close asked for.

        Audio stays queued meanwhile (bounded by the backlog cap in the send
        loop). An input that ends with nothing left to send ends the wait.
        """
        while not self._input_exhausted():
            pause = self._redial_at - time.monotonic()
            # "is True": when the queue cannot be inspected, dial (see the
            # tri-state note in _run_attempt).
            if pause <= 0 and not (
                self._redial_needs_audio
                and self._probe_pending_input_only_sentinels() is True
            ):
                break
            await asyncio.sleep(self.REDIAL_POLL_SECONDS)
        self._redial_needs_audio = False

    def _closed_by_server(self, code: int | None, reason: str | None) -> Exception:
        """
        The exception for a server that closed before the input ended, and
        the conditions for the next dial.
        """
        error = final_error(code, reason)
        if error is not None:
            return error

        message = retry_message(code, reason)
        if not is_busy(code, reason):
            self._busy_in_a_row = 0
            self._redial_needs_audio = code == IDLE
            return APIConnectionError(message)

        # A connection that worked ends the row. Its age counts from the dial,
        # not from the pause before it; without a socket there was none.
        worked = (
            self._final_received_this_attempt
            or self._interim_received_this_attempt
            or (
                self._ws is not None
                and time.monotonic() - self._attempt_started_at
                > self._conn_options.timeout
            )
        )
        self._busy_in_a_row = 1 if worked else self._busy_in_a_row + 1
        # Spread out, so that streams refused together do not return together.
        self._redial_at = time.monotonic() + redial_pause(
            code, reason, self._busy_in_a_row
        ) * random.uniform(1.0, 1.25)
        # Counted here as well: livekit-agents 1.8.8 starts its count again
        # after an attempt longer than the connect timeout, and the pause is
        # part of the attempt, so it would dial a busy server forever.
        return APIConnectionError(
            message, retryable=self._busy_in_a_row <= self._conn_options.max_retry
        )

    @staticmethod
    def _send_hit_a_closed_socket(
        exc: BaseException, ws: aiohttp.ClientWebSocketResponse
    ) -> bool:
        """Whether a send task failed on a dead socket, not on a silent one."""
        cause = exc.__cause__
        return isinstance(exc, APIConnectionError) and (
            ws.closed
            # TimeoutError is an OSError since Python 3.11
            or isinstance(cause, (aiohttp.ClientError, OSError))
            and not isinstance(cause, asyncio.TimeoutError)
        )

    async def _run_attempt(self) -> None:
        """
        One dial-and-exchange, with the verdict delegated to the gate.

        Invariant, and the reason this method reads the way it does: every
        `return` here is immediately preceded by a _finish_session call, and
        the last statement of the try block is a _finish_session call. There
        is no route from here to "the session ended" that does not pass
        through the gate, so no branch - including one added later - can
        report success without the gate weighing what was actually
        delivered.
        """
        # end_input() is flush() + close(): the LAST channel item is always
        # a _FlushSentinel, so "input fully consumed" must treat a closed
        # channel whose only remaining items are sentinels as consumed. The
        # earlier guard required qsize()==0, and the trailing sentinel
        # bypassed it: after attempt 1 died on the last audio frame, attempt
        # 2 found qsize()==1, dialed, consumed only the sentinel, sent a
        # bare Done and completed as SUCCESS - total transcript loss.
        #
        # `is True` is load-bearing: the probe is TRI-STATE and None means "I
        # could not look" (livekit renamed Chan._queue). Both shortcuts below
        # skip the exchange entirely and decide the session's fate from
        # inference alone, so NEITHER may be taken on an unverified probe:
        #   - the empty-session shortcut declared a channel that still held
        #     every audio frame of the session "nothing to transcribe" and
        #     completed as a clean SUCCESS with zero events - the exact
        #     total-loss-reported-as-success this design exists to prevent;
        #   - the already-consumed shortcut fabricated a TranscriptLostError
        #     for a session it never attempted, abandoning any audio still
        #     queued behind the unreadable probe.
        # Dialing instead costs one socket (and possibly a zero-duration
        # billing event); it cannot lose audio and cannot invent an outcome,
        # because whatever happens on that socket is judged by the gate.
        input_exhausted = self._input_exhausted()

        if self._closing:
            # aclose() cancelled an earlier attempt just as its time limit
            # struck, and it failed with that instead (Python 3.10, _wait.py).
            raise asyncio.CancelledError

        if input_exhausted and not self._audio_consumed:
            # No audio carrying signal ever entered this session (end_input()
            # with zero frames, or with nothing but silence) - there is
            # nothing to transcribe, so there is nothing to dial for. Dialing
            # anyway would ship a bare Done and force the engine to invent a
            # result for zero audio. This only short-circuits when end_input()
            # lands before the attempt starts (or on a retry); a zero-frame
            # session whose end_input() races in after the dial completes
            # normally over the wire.
            logger.debug(
                f"Stream {self._session_id} ended with no audio to "
                "transcribe; completing without dialing"
            )
            self._finish_session(
                self._outcome(
                    concluded=True,
                    detail="the session carried no audio to transcribe",
                )
            )
            return

        # A retry cannot replay streamed audio. If a previous attempt already
        # consumed the input then dialing a fresh socket would send a bare
        # "Done" and "complete" with whatever the engine makes of zero audio
        # - total transcript loss presented as success. Whether that is a
        # completion (the finals already made it out, and only audio past the
        # last one is unrecoverable) or an honest failure (nothing made it
        # out at all) is NOT decided here: the gate decides it from the same
        # facts every other exit is judged on.
        if input_exhausted:
            logger.debug(
                f"Stream {self._session_id} retry found the input already "
                "consumed by a previous attempt; completing without dialing"
            )
            outcome = self._outcome(
                concluded=False,
                detail=(
                    "the session's audio was consumed by an attempt that "
                    "failed before delivering it, and streamed audio "
                    "cannot be replayed"
                    + (
                        f" (last error: {self._last_failure})"
                        if self._last_failure
                        else ""
                    )
                ),
            )
            if self._last_speech_unanswered:
                outcome = replace(
                    outcome, delivered_final=False, delivered_interim=False
                )
            self._finish_session(outcome)
            return

        try:
            if self._diarize:
                ws = await self._voxist_stt._dial(
                    self._language, diarize_session=self._diarize_session
                )
                # The config message went out inside _dial, before any audio.
                self._diarize_asked_at = time.monotonic()
            else:
                ws = await self._voxist_stt._dial(self._language)
        except VoxistConnectionError as e:
            if e.close_code is not None:
                raise self._closed_by_server(e.close_code, e.close_reason) from e
            raise APIConnectionError(str(e)) from e

        self._ws = ws
        # Re-stamped now the socket exists, because the stall detector's
        # wall-clock floor measures ENGINE muteness and dialing is not the
        # engine's fault. _dial can park for up to a full window in the
        # process-wide rate limiter, and counting that park made the detector
        # fire on the first burst of audio after a throttled dial - audio that
        # had queued up while nothing could drain it. Stamped after, so the
        # engine is only charged for time it could have answered in. (_run
        # also stamps it, so an attempt that never reaches a socket still has
        # a sane origin.)
        self._attempt_started_at = time.monotonic()
        send_task = asyncio.create_task(
            self._send_audio_task(), name=f"send-{self._session_id}"
        )
        recv_task = asyncio.create_task(
            self._recv_results_task(), name=f"recv-{self._session_id}"
        )

        # Captured in the except clause below rather than read back out of
        # sys.exc_info() in the finally: exc_info() is frame-local exception
        # state and the teardown awaits, so relying on it to identify "the
        # exception currently propagating" is fragile by construction even
        # where it happens to work.
        in_flight: BaseException | None = None

        try:
            done, pending = await asyncio.wait(
                {send_task, recv_task}, return_when=asyncio.FIRST_COMPLETED
            )

            if send_task in done:
                exc = send_task.exception()
                if exc is not None:
                    # A write to a closed socket fails because the server
                    # closed first. The close says why, so give it a moment to
                    # be read, but not on a stalled connection: nothing is
                    # coming there.
                    if self._send_hit_a_closed_socket(exc, ws):
                        await asyncio.wait(
                            {recv_task}, timeout=self.CLOSE_TIMEOUT_SECONDS
                        )
                        if self._server_close and self._server_close[1] is not None:
                            raise self._closed_by_server(*self._server_close) from exc
                    raise exc

                # Input delivered and "Done" written. The trailing finals are
                # still being computed. How the exchange ends depends on the
                # engine - Banafo closes the socket, Kroko answers and holds
                # it open - so the wait is delegated to the drain, which
                # accepts either terminator (see _await_engine_finalization).
                if recv_task in pending:
                    drained = await self._await_engine_finalization(recv_task)
                    if drained is not None:
                        # The engine had its say and went idle, or it stayed
                        # mute past the backstop. Either way the drain
                        # reports FACTS, not a verdict: for one round the
                        # timeout was the only route into the outcome
                        # taxonomy, so a server that closed PROMPTLY after
                        # Done without ever sending a transcript skipped the
                        # whole decision and the session was reported as a
                        # clean success with zero transcripts.
                        self._finish_session(drained)
                        return
                    # The server closed the socket: fall through to the
                    # shared end-of-exchange handling below, which still
                    # inspects the receive task's exception first.

            if recv_task.done() and not recv_task.cancelled():
                exc = recv_task.exception()
                if exc is not None:
                    raise exc
                if not self._done_sent:
                    # The server ended the session while input was still
                    # flowing: an interruption, not a completion. Before this
                    # was classified explicitly, a mid-call close truncated
                    # the transcript silently and reported success.
                    raise self._closed_by_server(
                        *(self._server_close or (None, None))
                    )

            # The socket closed after "Done": one of the two acceptable
            # terminators (the Banafo-style one - Kroko never closes, and its
            # sessions end in the drain above). That still says NOTHING about
            # whether a transcript was produced - a gateway whose engine
            # crashed closes just as promptly, and an aiohttp heartbeat death
            # is indistinguishable from here (the receive iterator simply
            # ends, with no exception). The gate decides, weighing whether the
            # engine ever answered at all.
            self._finish_session(
                self._outcome(
                    concluded=True,
                    detail=(
                        "the server closed the socket after Done without "
                        "sending a transcript "
                        f"({why_closed(*(self._server_close or (None, None)))})"
                    ),
                )
            )

        except BaseException as exc:
            in_flight = exc
            raise

        finally:
            try:
                # cancel_and_wait (livekit's own helper) never awaits the
                # children directly - it waits on done-callbacks - so an
                # OUTER cancellation delivered while we sit here propagates
                # out of _run as it must. The previous pattern,
                # `with suppress(CancelledError): await task`, swallowed the
                # outer task's own cancellation whenever aclose() cancelled
                # _main_task while this finally was awaiting a child.
                await utils.aio.cancel_and_wait(send_task, recv_task)
            finally:
                # Retrieve every completed task's exception. When send and
                # recv both fail in the same FIRST_COMPLETED wake, only one
                # is raised; the other would surface at GC as "Task
                # exception was never retrieved", once per retry. The one
                # currently propagating out of the try block is skipped so
                # the primary failure is not double-logged as "secondary".
                for task in (send_task, recv_task):
                    if task.done() and not task.cancelled():
                        exc2 = task.exception()
                        if exc2 is not None and exc2 is not in_flight:
                            logger.debug(
                                f"Stream {self._session_id} secondary task "
                                f"failure in {task.get_name()}: {exc2!r}"
                            )
                if not ws.closed:
                    # ws.close() waits up to aiohttp's ws_close default of
                    # 10s for the peer's close ACK - dead air a wedged or
                    # failing peer must not be granted right after the drain
                    # was bounded to 5s for the same reason. On a failed (or
                    # cancelled) attempt the transport is aborted first, so
                    # the close below returns immediately; the clean path
                    # keeps the polite close but bounds it, aborting as the
                    # fallback.
                    if in_flight is not None:
                        transport = self._get_transport()
                        if transport is not None:
                            transport.abort()
                    try:
                        await wait_for(
                            ws.close(), timeout=self.CLOSE_TIMEOUT_SECONDS
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        transport = self._get_transport()
                        if transport is not None:
                            transport.abort()
                self._ws = None

    async def _await_engine_finalization(
        self, recv_task: asyncio.Task
    ) -> _SessionOutcome | None:
        """
        Wait out the post-"Done" exchange.

        Returns None when the SERVER closed the socket - the caller falls
        through to its shared end-of-exchange handling, which must still
        inspect the receive task's exception. Otherwise returns the outcome
        for the gate to judge.

        What ends it, whichever comes first:

        1. the socket closes - the API does so right after its last result;
        2. the API's JSON "done", sent just before that close;
        3. the engine's "Done!" on a socket that stays open, once a final has
           come after our Done and POST_FINAL_IDLE_SECONDS have been quiet;
        4. SESSION_DRAIN_TIMEOUT_SECONDS without an answer, or
           SESSION_DRAIN_MAX_SECONDS in all.

        A final alone does not: the engine emits one per silence-delimited
        segment, and the next one takes as long as its decoding does.

        A transcript that arrived BEFORE "Done" does not end the drain: it
        says the engine was working earlier, not that it has finished
        flushing. That is why the pre-Done state is snapshotted here rather
        than tested for non-emptiness. Ending the drain on a pre-Done
        transcript would also break the mute-server case that matters: a
        server which wedges the moment it is asked to finalize would pass as a
        clean ending, and a session whose last segment never came would be
        reported without the "trailing transcript may be missing" warning.

        The snapshot cannot miss the engine's answer even though it is taken
        after the write rather than at it: the caller resumes from
        asyncio.wait the moment the send task completes, a same-loop callback,
        while a response CAUSED by "Done" has to traverse the socket and be
        dispatched by the selector - never in the same batch of ready
        callbacks. And if it were ever missed, the drain would fall back to
        the backstop, which is the behaviour that preceded this method.

        Both facts the loop needs are read, not awaited: the receive task's
        completion is awaitable, but a transcript's arrival is not - the
        receive path carries no drain bookkeeping - so the monotonic
        timestamp _note_engine_progress maintains is polled at
        DRAIN_POLL_INTERVAL_SECONDS. That timestamp is the ONE fact this
        method borrows from the liveness detector, and it is the same fact:
        "the ASR engine returned a transcript frame at time T, on this
        socket".
        """
        # A FINAL, not any transcript: a post-Done partial proves the engine
        # is alive but not that it has finished, and returning on one would
        # truncate the final still in flight.
        #
        # Detected by COUNT, not by comparing timestamps: two finals stamped
        # within one tick of a coarse monotonic clock (~15.6ms on Windows
        # before Python 3.13) compare equal, and the timestamp version then
        # never saw the post-Done final at all - a healthy session ran the
        # full backstop and reported concluded=False on a final it had
        # actually delivered. A counter cannot alias.
        finals_before_done = self._finals_count_this_attempt
        text_finals_before_done = self._text_finals_this_attempt
        # With speaker labels on, the API holds a final until its labels are
        # known, and "Done!" behind the last of them, each at most
        # DIARIZE_LABEL_WAIT_SECONDS: the backstop grows by that much.
        drain_started = time.monotonic()

        while True:
            now = time.monotonic()
            # Recomputed each pass: the "on" can land after Done (the answer
            # takes up to 2.5 s), and a short session then needs the wait too.
            backstop = self.SESSION_DRAIN_TIMEOUT_SECONDS
            if self._labels_on:
                backstop += DIARIZE_LABEL_WAIT_SECONDS
            # The server is still working while text keeps coming, so the wait
            # counts from its last answer. Bounded all the same. Empty finals
            # are no answer: the engine can send them without end, and before
            # the one that has the text.
            last_answer_at = max(
                drain_started, self._last_text_transcript_at or drain_started
            )
            deadline = min(
                last_answer_at + backstop,
                drain_started + self.SESSION_DRAIN_MAX_SECONDS,
            )
            answered_after_done = (
                self._finals_count_this_attempt > finals_before_done
            )
            text_after_done = self._text_finals_this_attempt > text_finals_before_done
            # The API's own end of session, sent behind the last final and its
            # labels. It closes right after, so this only saves the wait for a
            # close that is slow to come.
            if self._api_sent_done:
                return self._outcome(
                    concluded=True,
                    detail="the API ended the session after its last result",
                )
            # The engine's "Done!" is weaker: it has been seen to outrun the
            # decode on a loaded server. So it ends the session only together
            # with a final with text after our Done (or labels, which come
            # before it) and POST_FINAL_IDLE_SECONDS of quiet. That quiet alone
            # does not: the next final can be longer in coming.
            acked_at = self._engine_acked_done_at
            if (
                acked_at is not None
                and (text_after_done or self._labels_on)
                and now - max(acked_at, last_answer_at) >= self.POST_FINAL_IDLE_SECONDS
            ):
                return self._outcome(
                    concluded=True,
                    detail=(
                        "the server sent Done! after its last result without "
                        "closing the socket"
                    ),
                )
            if now >= deadline:
                # An answer that arrived but had not yet gone quiet for the
                # idle margin still CONCLUDED the exchange - the engine did
                # what the protocol asks. Reporting concluded=False here was
                # both factually wrong ("sent no transcript" when it had) and
                # harmful: it denied the empty-verdict case, so a loaded pod
                # answering 4.7s after Done raised a fatal TranscriptLostError
                # on a session the engine had actually finalized.
                if answered_after_done:
                    return self._outcome(
                        concluded=True,
                        detail=(
                            "the engine returned its result after Done, then "
                            "neither sent Done! nor closed the socket"
                        ),
                    )
                # Quiet means no TEXT. The engine's empty-cadence pairs can
                # legitimately continue through the drain (a variant of the
                # measured 0.67s behaviour), and keying quiet on ANY
                # transcript made that healthy silence read as "still
                # talking" - concluded=False, and a no-text quiet session
                # fell through both quiet tiers to the terminal raise. What
                # actually distinguishes an engine mid-decode from cadence
                # noise is text: recognized speech rides text-bearing
                # partials (measured), so those - and only those - deny the
                # quiet.
                quiet_for = (
                    now - self._last_text_transcript_at
                    if self._last_text_transcript_at is not None
                    else None  # never any text: quiet by definition
                )
                if self._engine_acked_done and (
                    quiet_for is None
                    or quiet_for >= self.POST_FINAL_IDLE_SECONDS
                ):
                    # The engine acknowledged Done and has ACTUALLY been
                    # quiet - checked, not assumed. The first version
                    # concluded on the ack alone at the deadline, which
                    # classified an engine still streaming text partials
                    # (alive, mid-decode, just no final yet) as a concluded
                    # exchange and reported it "stayed quiet" while it was
                    # talking the whole time; with a pre-Done final on
                    # record, that read as a clean success over silently
                    # truncated text. An engine that finalized the trailing
                    # silence BEFORE end_input legitimately has nothing to
                    # send after Done - THAT is the case this branch exists
                    # for, and it is quiet by definition. A talking engine
                    # falls through to concluded=False below: the ending was
                    # imposed on it, and the gate says so. Concluding at the
                    # BACKSTOP with verified quiet is not the instant-ack
                    # exit two earlier findings killed: those concluded
                    # ~0.12s after Done and raced in-flight frames.
                    quiet_note = (
                        "no transcript text at all"
                        if quiet_for is None
                        else f"no transcript text for {quiet_for:.1f}s"
                    )
                    return self._outcome(
                        concluded=True,
                        detail=(
                            "the engine acknowledged Done and stayed quiet "
                            f"({quiet_note}) through the drain window "
                            "without closing the socket"
                        ),
                    )
                return self._outcome(
                    concluded=False,
                    detail=(
                        "the server sent no transcript after Done and did "
                        "not close the socket within "
                        f"{now - drain_started:.0f}s"
                    ),
                )

            done, _ = await asyncio.wait(
                {recv_task},
                timeout=max(
                    0.0, min(self.DRAIN_POLL_INTERVAL_SECONDS, deadline - now)
                ),
            )
            if done:
                return None

    @property
    def _final_delivered_in_session(self) -> bool:
        """
        Session-scoped: a FINAL_TRANSCRIPT reached the caller on ANY attempt.

        An alias, deliberately: the flag itself is set in _process_result,
        whose name (_final_received) does not state its scope. Every read that
        MEANS "the session" goes through this name instead, because the defect
        this pair of accessors exists to prevent was a use site that read one
        scope while looking like it read the other.
        """
        return self._final_received

    @property
    def _interim_delivered_in_session(self) -> bool:
        """
        Session-scoped: an INTERIM_TRANSCRIPT reached the caller on ANY
        attempt, this one included.

        _process_result only maintains a per-attempt flag, and _run clears it
        at the top of every attempt, so the session-scoped fact is the fold of
        the earlier attempts (_interim_delivered_before_this_attempt, updated
        in _run before the reset) with the current one.
        """
        return (
            self._interim_delivered_before_this_attempt
            or self._interim_received_this_attempt
        )

    @property
    def _known_text_loss(self) -> bool:
        """
        Text this session is KNOWN to have lost, from either route.

        Readable text: seen minus anything delivered. Unreadable text:
        lost by definition the moment it was seen - delivery flags cannot
        excuse content nobody could decode.

        ONE property, read by BOTH _outcome branches. It was inlined in the
        per-attempt branch only, and the session branch's defaulted False
        silenced every consumer on retry paths - the divergent-duplicate
        failure this file keeps re-learning.
        """
        return (
            self._text_seen_in_session
            and not self._final_delivered_in_session
            and not self._interim_delivered_in_session
        ) or self._unreadable_text_seen_in_session

    @property
    def _engine_reported_empty_this_attempt(self) -> bool:
        """
        Whether the engine finalized this attempt and found nothing in it.

        An engine that finalizes with {"type": "final", "text": ""} has told us
        it processed the audio and found nothing to transcribe. That
        distinguishes a participant sitting on an open mic (room noise,
        coughing, another language - all non-zero samples, so all "real audio"
        by _carries_signal) from an engine that crashed, which answers NOTHING.
        Both used to end in the same terminal TranscriptLostError, making a
        fatal error the default outcome for someone who never said anything.

        Three conditions, and note what is NOT among them:

        - A FINAL arrived on this socket (_last_final_at). A partial is not a
          finalization; an engine that opened a segment and died has rendered
          no verdict.
        - Nothing the engine sent carried text (_last_text_transcript_at,
          stamped by _process_result, cleared per attempt). Text the engine
          produced but the plugin failed to deliver is LOSS, not an empty
          report.

        There is deliberately NO comparison against when "Done" was written.
        An earlier version required _last_final_at >= _done_sent_at, and that
        was wrong twice over. It was too STRICT: an engine that finalized the
        trailing silence before end_input and then had nothing more to say
        sent nothing after Done, so a quiet participant went back to being
        fatal - the exact default this exemption exists to remove. And it was
        UNSOUND: those two stamps are unsynchronized time.monotonic() reads
        taken in different tasks (the send task writes one, the receive task
        the other), so a final the engine emitted BEFORE it saw Done could be
        received and stamped after the send returned. The verdict then turned
        on task interleaving, making both a false success and a false fatal
        reachable on ordinary engine behaviour.

        What carries the weight instead is a MEASURED engine property: a
        healthy engine emits a transcript frame roughly every 0.67s
        continuously, even on input carrying no speech (probed live - 37
        frames across 24s of digital zero, comfort noise, and a tone alike).
        So _bytes_sent_since_progress, the counter the stall detector already
        maintains, is a direct test of "was the engine still answering when
        the session ended": a healthy engine never lets it exceed about one
        second's worth, while an engine that wedged shows the entire
        post-wedge stretch. The third condition below requires it under
        EMPTY_VERDICT_MAX_UNANSWERED_SECONDS.

        This replaced `concluded` alone as the discriminator, which was too
        loose: the same 0.67s cadence sets _last_final_at within the first
        second of EVERY session via an empty final for the leading silence,
        so an engine that wedged right after it - while the user spoke for
        minutes - still produced concluded=True (the gateway closes after
        Done regardless) and the exemption certified the loss as a clean
        empty session. And it replaced a `_last_final_at >= _done_sent_at`
        ordering check before that, which was too STRICT (an engine that
        finalized the trailing silence before end_input made a quiet
        participant fatal) and UNSOUND (two unsynchronized monotonic reads in
        different tasks, so the verdict turned on task interleaving). The
        byte counter has neither problem: it is written only by the send task
        and read only after both tasks have ended, and a quiet participant
        passes because the engine keeps punctuating.

        Malformed text does NOT slip through this property unnoticed: a
        present-but-non-string "text" latches a session-scoped known-loss
        fact at the classification site (_unreadable_text_seen_in_session),
        and the gate bars both quiet tiers on it - so even when this
        property reads True for a drifted session (final seen, no readable
        text, small tail), the clean certificate is refused one step later.
        This property states only "the engine's answer read as empty"; the
        gate decides whether that emptiness may be believed.
        """
        if self._last_final_at is None or self._last_text_transcript_at is not None:
            return False
        unanswered_limit = int(
            self.EMPTY_VERDICT_MAX_UNANSWERED_SECONDS
            * self.WIRE_SAMPLE_RATE
            * 2  # Int16
        )
        # No rescue clause. Two were tried and each certified real loss as
        # clean: a recency test (gap <= 2.5s) rescued a wedge whose server
        # closed promptly, and a rate test (bytes >> real time across the
        # gap) rescued a wedge during BATCH input, whose bytes are faster
        # than real time by construction - unbounded loss certified clean.
        # There is no send-side signature that separates "the engine had not
        # answered YET" from "the engine never will"; what actually resolves
        # the burst case is TIME, and the drain already provides it: a live
        # engine answers a drained backlog during the post-Done drain
        # (resetting this counter before the verdict), and a close that
        # arrives with the tail still unanswered lands in the gate's middle
        # tier - completed with an explicit possible-loss warning - or, past
        # WEDGE_FATAL_UNANSWERED_SECONDS, in the fatal band. This clause
        # certifies CLEAN emptiness, and only a tail small enough that the
        # measured cadence proves the engine saw it qualifies.
        return self._bytes_sent_since_progress <= unanswered_limit

    def _outcome(self, *, concluded: bool, detail: str) -> _SessionOutcome:
        """
        Snapshot the facts the completion gate is allowed to decide on.

        Scoping is the whole subtlety here, and getting it wrong has shipped
        bugs in BOTH directions:

        - An attempt that consumed audio carrying signal is accountable for
          THAT audio and must be judged on what IT delivered. Keying on the
          session-scoped final flag once let a retry which lost an entire
          turn complete as success, because attempt 1 had delivered a final
          for an earlier turn.
        - An attempt that consumed no such audio - only silence, or only the
          trailing flush sentinel end_input() leaves behind - owes nothing
          and can lose nothing, so it is judged on the SESSION. Judging it on
          its own (necessarily empty) per-attempt flags killed a healthy
          session with a terminal TranscriptLostError when a connection blip
          made the retry ship nothing but the caller's trailing captured
          silence, after every final had already been delivered.

        Whichever branch applies, both delivery flags are read at the SAME
        scope. They were not: the session branch read the session flag for
        finals but the per-attempt flag for interims, and since that flag is
        cleared at the top of every _run, "only interims were delivered ->
        complete" could not be reached by any verdict a retry rendered. A
        session that had already shipped its text as interims, then hit a
        connection reset during the post-Done drain, came back on attempt 2
        with both delivery flags reading False and died with a terminal
        TranscriptLostError.

        Args:
            concluded: Whether the exchange ended on the protocol's terms.
            detail: How the attempt ended, for the resulting log or error.
        """
        if self._real_audio_this_attempt:
            return _SessionOutcome(
                delivered_final=self._final_received_this_attempt,
                delivered_interim=self._interim_received_this_attempt,
                unrecoverable_audio=True,
                concluded=concluded,
                detail=detail,
                audio_was_dropped=self._dropped_frames > 0,
                engine_reported_empty=self._engine_reported_empty_this_attempt,
                trailing_segment_unfinalized=(
                    self._trailing_segment_unfinalized
                    or self._unfinalized_text_in_session
                ),
                engine_answered=self._last_final_at is not None,
                undelivered_text_seen=self._known_text_loss,
                unreadable_text_seen=self._unreadable_text_seen_in_session,
                unanswered_tail_seconds=(
                    self._bytes_sent_since_progress
                    / (self.WIRE_SAMPLE_RATE * 2)
                ),
            )
        return _SessionOutcome(
            delivered_final=self._final_delivered_in_session,
            delivered_interim=self._interim_delivered_in_session,
            unrecoverable_audio=self._audio_consumed,
            concluded=concluded,
            detail=detail,
            # Deliberately NOT this attempt's engine acknowledgement. In this
            # branch the attempt shipped no audio carrying signal, so any
            # unrecoverable audio belongs to an EARLIER attempt whose socket is
            # gone - and this engine, which only ever saw silence, cannot
            # vouch for audio it never received. Claiming otherwise would let
            # an empty final for three frames of captured silence certify the
            # turn a dead attempt swallowed as "legitimately empty".
            audio_was_dropped=self._dropped_frames > 0,
            engine_reported_empty=False,
            trailing_segment_unfinalized=(
                self._trailing_segment_unfinalized
                or self._unfinalized_text_in_session
            ),
            # SESSION facts travel on the session branch too. Round 19
            # reproduced the round-18 silence through exactly this omission:
            # a retry that shipped only silence took this branch, both loss
            # facts defaulted False, and the gate's warnings and the fatal's
            # drift note all went quiet.
            undelivered_text_seen=self._known_text_loss,
            unreadable_text_seen=self._unreadable_text_seen_in_session,
        )

    def _finish_session(self, outcome: _SessionOutcome) -> None:
        """
        The single exit gate: decide what the outcome MEANS, then record it.

        This is the only place in the plugin that may conclude a session
        succeeded, and the only place that raises the terminal
        TranscriptLostError. It refuses to report success when the audio it
        is accountable for produced nothing, whatever route reached it - a
        drain that timed out, a server that closed instantly, or an input
        already consumed by a dead attempt. The taxonomy is expressed once,
        keyed only on the facts in ``outcome``:

          1. a final was delivered              -> success (warn if the
                                                   ending was not the
                                                   protocol's, so a trailing
                                                   final may be missing)
          2. only interims were delivered       -> success, loudly
          3. nothing delivered, the exchange
             concluded AND the engine answered
             for this audio with nothing but
             empty transcripts, AND no text was
             seen-and-lost this session, no
             segment left unfinalized, nothing
             dropped by us                       -> success, empty: the engine
                                                   processed the audio and
                                                   found nothing to
                                                   transcribe
          4. nothing delivered, exchange
             concluded, the engine answered
             but its last stretch of audio
             (<= WEDGE_FATAL_UNANSWERED_SECONDS)
             went unanswered, and no text was
             seen-and-LOST this session
             (delivered text does not bar), no
             segment left open, nothing
             dropped by us                     -> success WITH a warning
                                                   naming the unanswered
                                                   window: the ambiguous
                                                   middle, where a loaded
                                                   pod's stretched cadence
                                                   and a short-utterance
                                                   wedge are identical from
                                                   this side of the wire
          5. nothing delivered, real audio
             consumed and unreplayable          -> TranscriptLostError
          6. nothing delivered, nothing lost,
             exchange concluded                 -> success, empty
          7. nothing delivered, nothing lost,
             exchange never concluded           -> APIConnectionError: a
                                                   fresh dial may still work

        Case 3 is the one that took the longest to get right, and it is
        ordered before case 4 on purpose. "The engine produced no non-empty
        transcript" was treated as "the transcript was lost", so a session
        that behaved EXACTLY as the protocol prescribes - participant joins
        on an open mic and says nothing recognizable (room noise, coughing,
        a language the model does not serve), engine finalizes with
        {"type": "final", "text": ""}, exchange ends normally - died on a
        terminal TranscriptLostError. A real microphone never produces pure
        zeros, so _carries_signal counts that noise as real audio, which made
        it the DEFAULT outcome for a silent participant rather than an edge
        case. What separates it from genuine loss is not the audio and not
        the socket, but what the ENGINE said: no transcript frame at all, on
        an exchange that consumed real audio, is still case 4 - which is what
        keeps a crashed engine and a heartbeat death honest - and so is a
        frame that carried TEXT the caller never received.

        KNOWN LIMITATION, stated rather than half-fixed: case 1 asks whether
        ANY final was delivered, not whether the LAST one was. A session that
        delivered segment 1's final and lost segment 4's is a success here, and
        no fact available to this gate can tell the two apart - the protocol
        carries no segment count, no sequence number and no end-of-stream
        marker, and the engine the platform is moving to does not even close
        the socket. What IS detectable is covered: an exchange that ended
        without the engine answering "Done" has concluded=False, so case 1
        warns that a trailing transcript may be missing. Closing the gap for
        real needs new information on the wire (a final count, or an explicit
        end-of-stream frame), not a cleverer reading of what we have.

        Raises:
            TranscriptLostError: Case 5. Non-retryable by construction.
            APIConnectionError: Case 7. Retried by the framework.
        """
        try:
            if outcome.delivered_final:
                # Two independent reasons the tail may be missing, and the
                # segment evidence is what makes the second one knowable.
                #
                # `not concluded` is the old signal: the ending was imposed on
                # us, so anything still in flight is gone. But an exchange CAN
                # conclude - the engine acks Done, or answers and goes quiet -
                # while having left a numbered segment unfinalized, and that
                # case used to be reported as a clean success. Adding the ack
                # fast path made it commoner, because concluding early is
                # exactly what the fast path does.
                if outcome.trailing_segment_unfinalized:
                    logger.warning(
                        f"Stream {self._session_id} completing with an "
                        f"unfinalized engine segment: {outcome.detail} - the "
                        "engine transcribed an utterance it never finalized, "
                        "so that utterance IS missing from the transcript "
                        "(at the tail, or mid-session if a failed attempt "
                        "left it behind)"
                    )
                elif outcome.undelivered_text_seen:
                    # Delivered finals outrank the quiet tiers, but a KNOWN
                    # loss elsewhere in the session must not vanish behind
                    # them: unreadable drift after a delivered utterance
                    # latched this fact and used to complete in silence here.
                    # Only the unreadable route reaches this branch: a
                    # delivered final sets the session delivery flag, which
                    # zeroes the readable seen-minus-delivered conjunction.
                    logger.warning(
                        f"Stream {self._session_id} completing on the finals "
                        f"already delivered: {outcome.detail} - but "
                        "transcript frames with unreadable text were seen "
                        "this session (protocol drift), and that content is "
                        "KNOWN lost"
                    )
                elif not outcome.concluded:
                    logger.warning(
                        f"Stream {self._session_id} completing on the finals "
                        f"already delivered: {outcome.detail} - a trailing "
                        "transcript may have been lost"
                    )
            elif outcome.delivered_interim:
                # Complete rather than error: the text already reached the
                # caller as INTERIM_TRANSCRIPT events, the audio cannot be
                # replayed so no retry can improve the outcome, and erroring
                # would vaporize a session whose content was substantially
                # delivered. Trade-off, stated plainly: agent code that
                # consumes ONLY FINAL_TRANSCRIPT events still experiences
                # this as transcript loss - hence the prominent warning
                # instead of a silent success.
                logger.warning(
                    f"Stream {self._session_id} delivered only interim "
                    f"transcripts: {outcome.detail} - completing because the "
                    "text reached the caller as interims, but consumers that "
                    "read only FINAL_TRANSCRIPT events will see this "
                    "session's tail as lost"
                )
                if outcome.undelivered_text_seen:
                    # Same rule as the delivered-final tier: a KNOWN loss is
                    # loud on every path out. On this branch too only the
                    # unreadable route reaches here (delivered interims zero
                    # the readable conjunction).
                    logger.warning(
                        f"Stream {self._session_id} - transcript frames with "
                        "unreadable text were also seen this session "
                        "(protocol drift), and that content is KNOWN lost"
                    )
            elif (
                outcome.concluded
                and outcome.engine_reported_empty
                and not outcome.undelivered_text_seen
                and not outcome.trailing_segment_unfinalized
                and not outcome.audio_was_dropped
            ):
                # The engine answered for this audio and its answer was
                # "nothing". An empty result is a legitimate result: it is
                # what a participant who never said anything recognizable
                # produces, and the plugin must not turn that into a fatal
                # error. INFO rather than debug because a caller staring at a
                # session with no transcript deserves to find out from the
                # logs that the engine, not the plugin, decided it was empty.
                #
                # Gated on audio_was_dropped because the engine can only
                # report on audio it RECEIVED: with frames discarded to bound
                # the backlog, its "nothing" is not a verdict on the session
                # and this path would excuse the plugin's own loss.
                logger.info(
                    f"Stream {self._session_id} produced no transcript: "
                    f"{outcome.detail} - the engine processed the audio and "
                    "returned an empty result, so this is an empty session, "
                    "not a lost one"
                )
            elif (
                outcome.concluded
                and outcome.engine_answered
                and not outcome.undelivered_text_seen
                and not outcome.trailing_segment_unfinalized
                and not outcome.audio_was_dropped
                and outcome.unanswered_tail_seconds
                <= self.WEDGE_FATAL_UNANSWERED_SECONDS
            ):
                # The ambiguous middle. The exchange concluded per protocol
                # and the engine demonstrably worked, but its last stretch of
                # audio went unanswered - more than the clean-empty allowance,
                # less than anything only a wedge explains. A loaded pod's
                # stretched cadence and a wedge that ate a short utterance
                # both produce exactly this signature, and twelve review
                # rounds oscillated between the two misreadings: a binary
                # gate here either killed healthy quiet sessions with a
                # terminal error or certified eaten speech as a clean empty.
                # So the session COMPLETES - a false fatal destroys a healthy
                # session, while the audio is unreplayable either way - and
                # the warning states the bound honestly instead of an INFO
                # line certifying emptiness the engine never confirmed.
                logger.warning(
                    f"Stream {self._session_id} completing without a "
                    f"transcript: {outcome.detail} - the engine was answering "
                    "but had not answered the last "
                    f"~{outcome.unanswered_tail_seconds:.1f}s of audio when "
                    "the exchange ended; any speech in that window is lost "
                    "and cannot be retried"
                )
            elif outcome.unrecoverable_audio:
                # Real audio was consumed, nothing was delivered for it, and
                # it cannot be replayed: honest, non-retryable failure (see
                # TranscriptLostError - one error event, immediate
                # termination, no misleading "recoverable" retries).
                #
                # The routes here, exhaustively: the exchange was
                # interrupted (not concluded); or the engine never answered
                # at all this attempt; or text was seen - this attempt or a
                # dead one - and never reached the caller; or a segment was
                # left open; or we dropped frames ourselves; or the
                # unanswered tail exceeds WEDGE_FATAL_UNANSWERED_SECONDS,
                # past any plausible pod load. The clean-empty case and the
                # warned ambiguous-middle case above have already taken every
                # ending the engine can be believed about.
                # That is what keeps this raise meaningful instead of firing
                # on every silent participant: a crashed engine and a
                # heartbeat death both return NOTHING, and both still land
                # here.
                drift_note = (
                    " (transcript frames with unreadable 'text' were seen "
                    "this session - suspect a protocol/schema change, not "
                    "an engine wedge)"
                    if outcome.unreadable_text_seen
                    else ""
                )
                raise TranscriptLostError(
                    "no transcript was produced for audio that cannot be "
                    f"replayed: {outcome.detail}{drift_note}"
                )
            elif not outcome.concluded:
                # Nothing was lost, but the exchange never finished on the
                # protocol's terms. A fresh dial could legitimately succeed,
                # so let the framework retry (a retry with nothing left to
                # send lands in the no-audio short-circuit and completes
                # empty).
                raise APIConnectionError(outcome.detail)
            else:
                logger.debug(
                    f"Stream {self._session_id} completed with nothing to "
                    f"transcribe: {outcome.detail}"
                )

            self._session_complete = True
            logger.debug(f"Stream {self._session_id} session complete")
        finally:
            self._terminate_speaking()

    def _terminate_speaking(self) -> None:
        """
        Emit the END_OF_SPEECH a START_OF_SPEECH is owed, if any.

        Called from the gate's ``finally`` and again from _run's, so no exit
        - success, warn-complete, terminal loss, retryable interruption or
        cancellation - can leave the caller holding an unmatched
        START_OF_SPEECH. Downstream turn logic pairs the two events, so an
        unmatched START_OF_SPEECH strands a turn open indefinitely; for one
        round the TranscriptLostError raise sites bypassed the completion
        path entirely and did exactly that.

        Emitting it BEFORE an exception propagates is deliberate: the error
        event livekit emits afterwards then arrives with the speech state
        already closed. Idempotent - _speaking is the latch.
        """
        if not self._speaking:
            return

        self._speaking = False
        logger.debug(f"Stream {self._session_id} emitting END_OF_SPEECH")
        self._event_ch.send_nowait(
            SpeechEvent(
                type=SpeechEventType.END_OF_SPEECH,
                request_id=self._session_id,
            )
        )

    async def _send_audio_task(self) -> None:
        """
        Deliver audio to the socket; write "Done" when the input ends.

        The backlog bound is applied on consumption: when the queue behind the
        frame in hand exceeds the cap, the frame is discarded instead of sent,
        so the loop drains the excess at full speed and keeps the most recent
        audio. Nothing is ever removed from the channel out of order, so flush
        sentinels are always honoured in sequence.
        """
        frame_count = 0
        # Snapshot what was queued before draining EVER became possible -
        # once per SESSION, not per attempt. A per-attempt snapshot let every
        # retry grandfather the backlog the previous attempt accumulated, so
        # a chronically slow uplink could hold ~N x 120s across max_retry
        # attempts and the ceiling bounded nothing. Only the first park (the
        # window before any send loop existed) is exempt; from then on the
        # pop counter persists across attempts and everything else is
        # growth, subject to the bound - which restores the old absolute
        # guarantee for the rest of the session. The duration window is
        # per-attempt: it is an estimator, not an invariant, and a fresh
        # socket may carry a different frame regime.
        if not self._pre_drain_snapshot_taken:
            self._pre_drain_items = self._input_ch.qsize()
            self._pre_drain_snapshot_taken = True
        self._frame_durations.clear()

        async for data in self._input_ch:
            self._items_popped += 1
            frame_count += 1
            if frame_count % 100 == 0:
                logger.debug(
                    f"Stream {self._session_id} processing frame {frame_count}"
                )

            if isinstance(data, self._FlushSentinel):
                # Ship whatever the processor is holding so the engine has
                # the full segment to finalize.
                for chunk in self._audio_processor.flush():
                    await self._send_audio_chunk(chunk)

                # end_input() is flush() + close(), so the LAST item of every
                # session is a sentinel. A sentinel pulled with the channel
                # already closed and nothing behind it is therefore END OF
                # SESSION, not a segment boundary: "Done" (written right
                # after this loop) forces the engine flush on its own, so the
                # endpointing silence would be pure waste - 400ms of extra
                # latency per turn, up to 20s of it on a stalling uplink.
                # A sentinel with the channel still open (or with more items
                # behind it) is a genuine mid-session flush() and keeps the
                # silence injection.
                #
                # The predicate is _pending_input_only_sentinels, the SAME one
                # the exhausted-input guard in _run uses - not a second
                # expression that means roughly the same thing. This check was
                # `qsize() == 0` for one round, which made the commonest VAD
                # pattern of all - flush() immediately followed by
                # end_input(), i.e. two ADJACENT sentinels - see qsize()==1
                # on the first sentinel and inject 400ms of endpointing
                # silence before a "Done" that forces the engine flush
                # anyway: pure dead air at the end of every turn.
                if self._input_ch.closed and self._pending_input_only_sentinels():
                    continue
                await self._on_segment_end()
                continue

            if isinstance(data, rtc.AudioFrame):
                # The frame has irrevocably left the channel - whether it is
                # sent or dropped below, a later retry can never replay it -
                # so both consumption flags are set BEFORE the drop check.
                # Only frames carrying signal count: a frame of pure silence
                # could not have produced a transcript, so its loss is not
                # transcript loss. Session flag for the top-of-run guard,
                # per-attempt flag for the outcome scoping in _outcome.
                if self._carries_signal(data.data):
                    self._audio_consumed = True
                    self._real_audio_this_attempt = True
                self._note_frame_duration(_frame_seconds(data))
                if self._backlog_exceeds_the_bound():
                    self._note_dropped_frame()
                    self._audio_clock.skipped(data.samples_per_channel)
                    continue

                self._unreported_seconds += _frame_seconds(data)
                if self._unreported_seconds >= self.USAGE_REPORT_SECONDS:
                    self._report_usage()

                frame_bytes = bytes(data.data)
                # Sliced, not rejected. The processor raises a bare ValueError
                # above MAX_FRAME_SIZE_BYTES (a resource-exhaustion guard), and
                # that ValueError is not an APIError, so it escaped the whole
                # error taxonomy: it unwound _run without the completion gate
                # ever running, leaving _session_complete False and killing the
                # stream with a bare ValueError at the call site. Legitimate
                # callers hit it - a batch caller pushing ~11s of 48kHz mono,
                # or livekit's own AudioResampler emitting a large frame.
                #
                # Slicing satisfies what the guard is actually for (bounded
                # allocation per call) without discarding audio: the processor
                # buffers across calls, so N sequential slices yield the same
                # chunk stream as one oversized call would have. Slices are
                # sample-aligned because the limit is even and the processor
                # reads mono Int16.
                for piece in self._iter_frame_slices(frame_bytes):
                    for chunk in self._audio_processor.process_audio_frame(piece):
                        await self._send_audio_chunk(chunk)
                self._check_server_liveness()
            else:
                logger.warning(
                    f"Stream {self._session_id} unexpected data type: {type(data)}"
                )

        # Input channel closed: the session is over. end_input() pushed a
        # final sentinel before closing, so the processor is already flushed;
        # a second flush() returning [] is the expected no-op.
        for chunk in self._audio_processor.flush():
            await self._send_audio_chunk(chunk)

        if self._ws is not None and not self._ws.closed:
            await self._send_with_timeout(
                self._ws.send_str("Done"), "Done signal"
            )
            self._done_sent = True
            logger.debug(f"Stream {self._session_id} sent Done signal")
        elif not self._done_sent:
            # No socket to finalize on - the session cannot complete cleanly.
            raise APIConnectionError(
                "connection lost before the Done signal could be sent"
            )

    async def _on_segment_end(self) -> None:
        """
        Flush policy hook: synthesize silence to force engine endpointing.

        The engine finalizes per silence-delimited segment, but it needs
        ~300ms of silence ON THE WIRE to endpoint. A caller that only pushes
        speech frames (VAD-gated capture that stops pushing during silence)
        never puts that silence on the wire, so its flush() would otherwise
        produce no final at all. Sending flush_silence_seconds of zeros
        (VoxistSTT config, default SEGMENT_SILENCE_SECONDS, sent in 100ms
        chunks: rounded half to even, so 1.25 s sends 1.2 s) provides the
        endpointing trigger without "Done" - the session (and socket) stay
        open for the next segment. The engine clocks audio, not wall time, so
        the same zeros also end a segment early for a caller that streams its
        real silence: VoxistSTT.flush_streams() at the caller's VAD end of
        speech gets the final without waiting for that silence to stream in.

        The zeros are built directly at the 16kHz wire rate and go through
        _send_audio_chunk like any other audio; they deliberately BYPASS the
        AudioProcessor, which would resample them as if they were caller-rate
        input. The whole segment-boundary policy lives in this one hook.

        They are also excluded from the liveness byte count: this is OUR
        audio, not the caller's, and injecting it must never move a detector
        whose whole question is "how much of the caller's audio has the
        server swallowed in silence".

        NOTE: pending live-probe confirmation against the real engine. If the
        probe shows the engine does not finalize on injected silence, this
        hook is where the policy changes - nothing else in the loop assumes
        it.
        """
        # 100ms chunks, matching the normal streaming cadence
        chunk = np.zeros(self.WIRE_SAMPLE_RATE // 10, dtype=np.int16)
        seconds = self._config.get("flush_silence_seconds", self.SEGMENT_SILENCE_SECONDS)
        for _ in range(round(seconds * 10)):
            await self._send_audio_chunk(chunk, caller_audio=False)

    def _probe_pending_input_only_sentinels(self) -> bool | None:
        """
        Whether nothing but flush sentinels remains in the input channel:
        True, False, or None for "could not look".

        THE single probe for "no audio remains in the input channel", used
        (directly or through _pending_input_only_sentinels) by both places
        that need that fact:

        - the exhausted-input guards in _run_attempt: sentinels are segment
          markers, not data, so a closed channel holding only sentinels is
          semantically CONSUMED - draining it can produce no audio, only
          boundaries with nothing between them. end_input() always leaves
          exactly this state behind (flush() then close()), which is why the
          guards cannot key on qsize()==0;
        - the send loop's end-of-SESSION detection: a sentinel with only
          sentinels behind it on a closed channel is the one end_input()
          queued, not a segment boundary.

        These were two different expressions for one round - the guard used
        this helper while the send loop still tested qsize()==0 - and the
        divergence cost 400ms of dead air on every flush()+end_input() turn.
        One probe, one meaning, both callers.

        Reads Chan._queue, the deque backing qsize() - livekit exposes no
        peek. If that private attribute ever moves, this reports None rather
        than guessing, because the safe answer is NOT the same for both
        callers and collapsing it to one bool got that wrong in both
        directions at once:

        - answering True let the empty-session shortcut declare a channel
          still holding every frame of the session "nothing to transcribe"
          and complete as a clean SUCCESS with zero events - the total
          transcript loss the shortcut exists to prevent, delivered by the
          fail-safe itself. It also fabricated a TranscriptLostError for a
          consumed-input retry that was never attempted.
        - answering False would restore exactly the pre-fix qsize()==0
          behaviour in the SEND LOOP: a boundary that never happened, 400ms
          of dead air per turn.

        So the callers decide: the guards refuse to shortcut on None and dial
        instead (one socket, no inference), while
        _pending_input_only_sentinels keeps answering True for the send loop,
        where the cost of being wrong is a merged segment.
        """
        queue = getattr(self._input_ch, "_queue", None)
        if queue is None:
            if not self._sentinel_probe_failed:
                self._sentinel_probe_failed = True
                logger.warning(
                    f"Stream {self._session_id} cannot inspect the input "
                    "channel's backing queue: livekit's Chan._queue has "
                    "moved, so this livekit-agents version is not compatible "
                    "with the plugin's input-exhaustion check. The session "
                    "will be run over the wire instead of short-circuited, "
                    "which can cost a segment boundary or a socket but can "
                    "never lose audio the channel still holds."
                )
            return None
        return all(isinstance(item, self._FlushSentinel) for item in tuple(queue))

    @staticmethod
    def _iter_frame_slices(frame_bytes: bytes) -> Iterator[bytes]:
        """
        Yield frame_bytes in pieces the audio processor will accept.

        Yields the frame unchanged in the overwhelmingly common case, so the
        hot path pays one comparison. See the call site for why an oversized
        frame is sliced rather than rejected.
        """
        limit = MAX_FRAME_SIZE_BYTES
        total = len(frame_bytes)
        if total <= limit:
            yield frame_bytes
            return
        logger.warning(
            f"Frame of {total}B exceeds the {limit}B processor "
            "limit; sending it in slices rather than dropping it"
        )
        start = 0
        while start < total:
            end = min(start + limit, total)
            # With preserve_short_frames=False the processor silently discards
            # anything below MIN_FRAME_SIZE_BYTES ("Frame too small ... Skipping
            # frame"; the default keeps it, and borrowing is then harmless), so
            # a naive fixed-stride slice loses its tail whenever the remainder
            # lands in [2, MIN-1) - i.e. for any frame whose length mod the
            # limit is tiny. Borrow from this slice so the remainder clears the
            # floor; both stay even, since limit and MIN are even and the
            # processor reads mono Int16.
            remainder = total - end
            if 0 < remainder < MIN_FRAME_SIZE_BYTES:
                end -= MIN_FRAME_SIZE_BYTES - remainder
            yield frame_bytes[start:end]
            start = end

    def _note_frame_duration(self, frame_seconds: float) -> None:
        """
        Feed one popped frame's duration into the WINDOWED mean.

        Windowed, not attempt-global: a caller that plays a pre-recorded
        prompt as ~1s frames and then switches to live 10ms capture left a
        global mean near 1s for thousands of pops, so an ordinary scheduling
        hiccup's 130-frame live queue read as 130s and live speech was
        dropped - the mirror image of the one-large-frame false positive the
        mean was introduced to fix. Fifty frames is half a second of live
        audio: the estimate converges to the new regime almost immediately
        after a frame-size change, while one odd frame among fifty still
        cannot swing it.
        """
        if frame_seconds <= 0:
            return
        self._frame_durations.append(frame_seconds)  # maxlen evicts for us

    def _backlog_exceeds_the_bound(self) -> bool:
        """
        True when the unsent backlog GROWN SINCE DRAINING BEGAN is past
        MAX_INPUT_BACKLOG_SECONDS.

        O(1) on the hot path and it infers nothing about the producer - see
        the constant for why three attempts at intent inference all failed.
        Two refinements over the first ceiling, each fixing a measured false
        positive:

        1. The estimate uses the RUNNING MEAN frame duration of this attempt,
           not the frame in hand. Estimating from the current frame made the
           error unbounded in the lossy direction: one ~11s frame (the size
           _iter_frame_slices exists for) put frame_seconds at ~10.9, so the
           bound tripped at depth 12 - a depth any live pipeline reaches
           during an ordinary scheduling hiccup - and discarded the large
           frame when the true backlog was a couple of seconds. The mean of a
           10ms stream barely moves when one large frame passes through, and
           the queue's composition is best estimated by the distribution of
           what has actually been popped from it.

        2. Frames that were ALREADY QUEUED when the send loop started are
           excluded (the _pre_drain_items snapshot, consumed by counting
           pops). Audio that accumulated while nothing could drain - above
           all the dial parked in the rate limiter for up to a full window,
           twice on the stale-token path - is not evidence of overload, and
           counting it turned a throttled dial into the send loop discarding
           the start of the caller's speech. The exclusion cannot unbound
           memory: what queued pre-drain was already allocated by
           push_frame(), is bounded by park-plus-dial time, and dropping it
           would reclaim a queue slot, not the allocation. The ceiling's real
           job - stopping unbounded GROWTH against a slow uplink - applies to
           exactly the frames this counts.

        Blind (never drops) until at least one frame duration has been
        measured: with nothing to estimate from, guessing would drop audio.

        Returns:
            True if this frame should be dropped to bound the backlog.
        """
        if not self._frame_durations:
            return False
        remaining_pre_drain = max(
            0, self._pre_drain_items - self._items_popped
        )
        # Estimate error, stated: qsize() counts queued flush sentinels as
        # items, so each one is billed as a mean-duration frame here. With
        # the windowed mean tracking the live regime this is at most a few
        # frames' worth against a 120s ceiling; the queue's composition is
        # not observable without reaching into livekit's private deque.
        subject_frames = self._input_ch.qsize() - remaining_pre_drain
        if subject_frames <= 0:
            return False
        # Summed at the read site: an incrementally adjusted companion sum
        # was redundant derivable state with a two-field pairing invariant
        # (clear both, seed both) and its own drift. Fifty floats per popped
        # frame is noise.
        mean = sum(self._frame_durations) / len(self._frame_durations)
        return subject_frames * mean > self.MAX_INPUT_BACKLOG_SECONDS

    def _pending_input_only_sentinels(self) -> bool:
        """
        The send loop's view of the probe: True also when it could not look.

        End-of-SESSION detection has to answer yes or no, and the two
        directions are not symmetric here. A wrong True skips one boundary's
        endpointing silence, merging two segments into one final. A wrong
        False injects 400ms of silence before a "Done" that forces the engine
        flush anyway - dead air at the end of every turn. So an unreadable
        queue takes the cheaper mistake.

        Kept as a separate method from the probe because the guards in
        _run_attempt must NOT see that collapse: for them an unverified probe
        means "run the session and find out", not "the input is consumed".
        """
        return self._probe_pending_input_only_sentinels() is not False

    def _note_segment(
        self, msg_type: object, segment: object, *, has_text: bool
    ) -> None:
        """
        Track which engine segment holds undelivered TEXT, and which has been
        finalized.

        The engine numbers its segments and the number INCREMENTS per
        finalized utterance - measured live on api-asr.voxist.com, where 12s
        of French produced segments 0, 1, 2 with a final for each. That makes
        "did the engine transcribe something it never finalized?" a directly
        observable fact, where before it was only guessable. It closes a
        limitation this plugin carried as unfixable: the completion gate could
        tell whether ANY final had been delivered but not whether the LAST one
        had, so a session that lost its trailing utterance reported success.

        A partial opens a segment ONLY when it carries text, and that gate is
        load-bearing, not cosmetic. The same live measurement shows the engine
        emits an EMPTY partial/final pair roughly every 0.67s continuously -
        even on pure silence - reusing the current segment number. Counting
        those opened a "segment" every cadence tick, so any session that ended
        between a partial and its final (which the Done-ack fast path makes
        the ordinary case) warned that a trailing utterance IS missing when
        nothing was ever there. Text is the difference between "the engine was
        transcribing something" and "the engine was punctuating silence"; only
        the former can be lost.

        A final closes its segment only when IT TOO carries text. Empty
        finals touch neither maximum - "a final closes regardless" was the
        rule here twice, and both versions silenced the trailing-loss
        warning: first when an empty cadence final REUSED the open text
        segment's number, then (after a same-number guard) when a
        HIGHER-numbered empty cadence final raised the finalized maximum
        past the open one via max().

        Non-integer or absent values are ignored rather than guessed: an
        engine variant that omits the field simply leaves this blind, which
        degrades to the previous behaviour instead of inventing loss.
        """
        if not isinstance(segment, int) or isinstance(segment, bool):
            return
        if msg_type == "partial":
            if not has_text:
                return
            self._open_segment = (
                segment
                if self._open_segment is None
                else max(self._open_segment, segment)
            )
        else:
            # EMPTY finals update NOTHING here. The first guard only refused
            # to close the segment number currently open, but the maxima are
            # running maxima: a HIGHER-numbered empty cadence final (the
            # engine having moved on) still raised _finalized_segment past
            # the open one and silenced the trailing-loss warning for text
            # nobody ever saw finalized. Segment accounting is text-driven on
            # BOTH sides: text partials open, text finals close, and the
            # cadence's empty traffic - which reuses and outruns segment
            # numbers on its own schedule - contributes nothing either way.
            # Residual, stated: an engine that emits a text partial and then
            # genuinely retracts it (finalizing the segment empty) leaves the
            # segment open and produces a spurious trailing-loss warning - a
            # wrong log line, against silently vouching for lost text.
            if not has_text:
                return
            self._finalized_segment = (
                segment
                if self._finalized_segment is None
                else max(self._finalized_segment, segment)
            )

    @property
    def _trailing_segment_unfinalized(self) -> bool:
        """
        True when the engine transcribed TEXT into a segment it never
        finalized.

        Precise where the old "a trailing transcript MAY have been lost"
        warning was a guess - and honest where the first version of this was
        not: it opened segments on empty partials too, so the warning fired on
        the engine's ordinary silence-punctuation cadence. Blind (False) when
        the engine never numbered a text-bearing partial, which is the honest
        reading: no evidence of loss.

        Coherence with the empty-result exemption is by construction, not by
        coordination: a text partial also stamps _last_text_transcript_at, and
        the exemption requires that to be None, so no session can take both the "engine
        found nothing" path and this "text went unfinalized" warning.
        """
        if self._open_segment is None:
            return False
        if self._finalized_segment is None:
            return True
        return self._open_segment > self._finalized_segment

    def _note_engine_progress(self, *, is_final: bool) -> None:
        """
        Record that the ASR engine produced a transcript; clears the budget
        _check_server_liveness measures.

        Called ONLY for "partial"/"final" frames, and that narrowness is the
        whole point. The detector exists to catch a server whose WS layer is
        healthy while the engine behind it has wedged, so it must credit only
        evidence the ENGINE is consuming audio. An earlier version reset the
        budget at the top of the receive loop, before any classification, so
        every frame counted - including the gateway's own pub/sub control
        frames ({"type": "redirect", ...}), unknown types, non-object JSON,
        and frames that failed to parse at all. A gateway emitting any of
        those on a timer would hold the budget at zero forever and the
        detector could never fire, which is exactly the failure it was added
        to catch.

        A transcript with empty text still counts: a segment the engine
        finalized as silence is proof it processed the audio.

        Frames NOT credited are still handled normally by the caller - they
        are logged, and {"type": "error"} still raises. They simply do not buy
        the server another STALL_DETECTION_SECONDS of muteness.

        Setting _last_progress_at RESETS the detector's budget and moves the
        origin of its wall-clock floor; it does not disarm anything. A version
        briefly shipped in this PR did disarm permanently on the first
        transcript, which left the agent deaf for whole calls after a
        mid-session wedge AND reported success - see _check_server_liveness,
        which now documents why a resettable budget is safe (measured: the
        engine emits a partial/final pair roughly every 0.67s even on input
        carrying no speech).

        Args:
            is_final: Whether the frame was a "final" rather than a "partial".
                Both prove the engine is alive, so both clear the budget, but
                only a final is a FINALIZATION - which is what the post-Done
                drain waits for. Ending a turn on a post-Done partial would
                truncate the final that was still coming.
        """
        now = time.monotonic()
        if now - self._attempt_started_at > self._conn_options.timeout:
            # A connection that lasted and still answers ends the count of
            # failures in a row, also while nobody speaks. Only a transcript
            # with text did in livekit-agents 1.9. One that dies sooner still
            # counts, or an engine that keeps crashing would be dialed forever.
            # The method (1.9) also tells an adapter around this stream.
            mark = getattr(self, "_mark_provider_progress", None)
            if callable(mark):
                mark()
            else:
                self._num_retries = 0
        self._bytes_sent_since_progress = 0
        self._last_progress_at = now
        if is_final:
            self._last_final_at = now
            self._finals_count_this_attempt += 1

    def _check_server_liveness(self) -> None:
        """
        Detect a mute-but-connected server; called per caller frame sent.

        aiohttp's heartbeat only catches transport death - the gateway's WS
        layer answers pings even when the engine behind it is wedged. The
        question that matters is therefore "how much of the caller's audio
        has the server swallowed without transcribing any of it", and that is
        what is measured: caller-audio BYTES written to this socket since the
        engine last returned a transcript (_bytes_sent_since_progress, reset
        by _note_engine_progress), against the byte-equivalent of
        STALL_DETECTION_SECONDS of audio at the 16kHz wire rate. Non-transcript
        frames do not clear it - a chatty gateway is not a working engine.

        Counting delivered audio rather than wall time is what makes this
        self-normalising, and each property fixes a defect the previous
        amplitude-gated wall clock had:

        - A silent caller sends few or no bytes, so it cannot trip the bound
          however long it stays silent. The old unconditional 30s receive
          watchdog false-fired on exactly that.
        - The count resets on every message and is a measure of audio in
          flight, not "time since the first loud frame". The latched clock it
          replaces was never cleared by subsequent silence, so a cough
          followed by 35s of quiet killed a healthy session at the start of
          the next utterance.
        - A quiet or under-gained speaker delivers the same byte volume as a
          loud one, so a wedged server is detected for them too. The
          amplitude gate never armed at all below its threshold, and those
          sessions only discovered the wedge as zero transcripts at
          end_input - terminally, instead of retrying mid-call.
        - There is no per-frame numpy copy left on the hot path: the old gate
          built an int32 copy of every frame to compute a peak.

        Two consequences worth stating, since the unit is audio and not
        seconds:

        - A caller that pushes CONTINUOUS audio (a non-VAD capture streaming
          comfort noise) through a 30-second user pause can trip the bound
          against a healthy-but-quiet server, costing a redial. That is a
          retryable APIConnectionError which loses only the silence in
          flight, and it is the direction to err in - the alternative is a
          wedged engine going undetected for every speaker the amplitude gate
          could not hear.
        - A caller that pushes FASTER than real time (batch or file
          transcription) reaches the bound sooner in wall-clock terms, which
          is correct: the server has been handed 30s of audio either way.

        Evaluated inline in the send loop - no watchdog task to create,
        cancel, or leak. Worst-case detection delay is one frame period past
        the bound, noise against 30s.

        Raises:
            APIConnectionError: The server was handed STALL_DETECTION_SECONDS
                of audio and sent nothing; the framework redials.
        """
        # Derived at call time, not as a class constant, so the one source of
        # truth stays STALL_DETECTION_SECONDS.
        budget = int(
            self.STALL_DETECTION_SECONDS * self.WIRE_SAMPLE_RATE * 2  # Int16
        )
        # Two independent conditions must BOTH hold, and neither the byte
        # budget nor the clock is ever permanently disarmed. Three earlier
        # versions each failed differently and the history is the rationale:
        #
        # - An amplitude gate (peak 500) armed the detector only for loud
        #   audio, so a quiet or under-gained speaker never armed it and a
        #   genuine wedge went undetected for exactly the sessions that most
        #   needed it. Must not come back; see
        #   tests/test_stream.py::...::test_quiet_speaker_wedge_is_detected,
        #   whose audio peaks at 60.
        #
        # - Counting every byte with no clock let livekit's continuously
        #   pushing pipeline accumulate the full budget during an ordinary
        #   user pause and kill a healthy attempt. Hence the wall-clock floor
        #   below.
        #
        # - Disarming permanently on the first transcript (briefly shipped in
        #   this PR) was far worse than either: an engine that answered once
        #   at t=4s and wedged at t=6s was never policed again, so a 10-minute
        #   call went entirely undetected AND the end-of-session gate reported
        #   SUCCESS, because that early final set delivered_final. The
        #   "backstop" the code claimed did not exist.
        #
        # What makes a resettable budget safe against the silence false
        # positive is a property of the engine, and it is now MEASURED rather
        # than inferred. Probed live against api-asr.voxist.com (lang=fr): the
        # engine emits a partial/final pair roughly every 0.67s CONTINUOUSLY -
        # 37 frames across 24 seconds of input carrying no speech - for pure
        # digital zero, for comfort noise at peak 60, and for a non-speech
        # tone alike. Every one of those clears the budget, so a healthy engine
        # cannot accumulate it however long the user stays quiet, and only an
        # engine that has genuinely stopped talking lets it run.
        #
        # (An earlier note here derived this from --enable-endpoint=true and
        # sherpa-onnx convention. That flag turned out to appear only in a
        # comment in the Banafo entrypoint, so the reasoning was unsound even
        # though the conclusion held; the probe is what establishes it.)
        if self._bytes_sent_since_progress <= budget:
            return

        # Wall-clock floor. The byte budget alone is not enough: a sender
        # faster than real time reaches 30s worth of audio in seconds, so a
        # batch/file caller - or a live caller's catch-up burst after a
        # network hiccup - tripped the detector on a perfectly healthy engine
        # that simply had not been given 30s of wall time to respond. The
        # retry then found the input already consumed and escalated to a
        # terminal TranscriptLostError, so a false positive here destroyed
        # the session outright.
        #
        # Measured from the engine's last transcript, or from the moment the
        # socket was established when none has arrived - i.e. from the last
        # point at which the engine could have been believed healthy. For a
        # real-time caller both conditions cross at the same moment, so this
        # costs nothing in the case the detector was designed for; it only
        # holds back the fast sender.
        #
        # NOT from the start of _run: _attempt_started_at is stamped after the
        # dial precisely because dialing can park for up to a full window in
        # the rate limiter, and counting that park as engine muteness made the
        # detector fire on the first burst of audio after a throttled dial -
        # the exact false positive this floor exists to prevent.
        silent_since = self._last_progress_at or self._attempt_started_at
        mute_seconds = time.monotonic() - silent_since
        if mute_seconds < self.STALL_DETECTION_SECONDS:
            return

        logger.warning(
            f"Stream {self._session_id} has sent "
            f"{self._bytes_sent_since_progress}B of audio "
            f"(>{self.STALL_DETECTION_SECONDS}s worth) over {mute_seconds:.1f}s "
            "without a single transcript - the server is connected but the "
            "engine has never responded; abandoning the attempt"
        )
        raise APIConnectionError(
            "no response from server while streaming audio"
        )

    @staticmethod
    def _carries_signal(frame_data: object) -> bool:
        """
        True if a caller frame carries any signal at all.

        Decides whether consuming the frame counts as consuming
        unreplayable audio, which is what the completion gate's loss verdict
        keys on. An all-zeros frame (VAD zero-fill, synthesized padding,
        muted capture) could not have produced a transcript, so losing it is
        not transcript loss - treating every frame as real audio made a
        retry that shipped nothing but trailing silence look like a session
        whose transcript had vanished.

        Deliberately an all-zeros test rather than an amplitude threshold,
        and the asymmetry is the reason: mistaking silence for speech only
        costs a spurious honest error, while mistaking quiet speech for
        silence would let a lost transcript be reported as a clean, empty
        success - the exact failure class this design exists to make
        impossible. Near-silent-but-nonzero comfort noise therefore counts
        as real audio.

        Cheap by construction: a zero-copy int16 view and one reduction, no
        int32 promotion, on the per-frame hot path.
        """
        samples = np.frombuffer(frame_data, dtype=np.int16)  # type: ignore[call-overload]
        return bool(samples.any())

    @property
    def dropped_frames(self) -> int:
        """
        Audio frames discarded to bound the input backlog.

        Non-zero means the transcript for this stream has gaps: the uplink
        could not keep up and audio was deliberately dropped. Exposed so a
        caller can tell a lossy transcript from a complete one - the loss is
        otherwise only visible in the logs, and the emitted events look
        normal.
        """
        return self._dropped_frames

    def _note_dropped_frame(self) -> None:
        """
        Count a dropped frame and report it, rate-limited.

        The drop condition persists for as long as the uplink is behind, and
        the send loop iterates per 10ms frame, so logging every drop would
        emit ~100 lines/second per stream during exactly the overload being
        reported.
        """
        self._dropped_frames += 1

        now = time.monotonic()
        if (
            self._last_drop_log is not None
            and now - self._last_drop_log < self.DROP_LOG_INTERVAL_SECONDS
        ):
            return
        self._last_drop_log = now

        logger.warning(
            f"Stream {self._session_id} dropping audio to bound the input "
            f"backlog (cap {self.MAX_INPUT_BACKLOG_SECONDS}s of audio, "
            f"{self._dropped_frames} dropped so far on this stream) - the "
            "uplink is not keeping up with real time, so the transcript will "
            "have gaps"
        )

    async def _send_with_timeout(self, coro: Awaitable[None], what: str) -> None:
        """
        Await a WebSocket send, bounded by SEND_TIMEOUT_SECONDS.

        Every send on this stream goes through here. aiohttp's drain has no
        timeout of its own, so an unbounded send would block the send loop
        indefinitely while the input backlog grows. On a stall the transport
        is aborted - a cancelled send may have left a frame mid-flight, so
        the socket is no longer safe to write to - and the failure surfaces
        as APIConnectionError for the framework to retry.

        Args:
            coro: The send coroutine to await
            what: Short description for the error path (e.g. "audio chunk")

        Raises:
            APIConnectionError: If the send stalls past SEND_TIMEOUT_SECONDS.
        """
        try:
            await wait_for(coro, timeout=self.SEND_TIMEOUT_SECONDS)
        # TimeoutError MUST be handled before OSError: on Python 3.11+
        # asyncio.TimeoutError is builtins.TimeoutError, an OSError subclass,
        # so the ordering decides which branch a stall takes.
        except asyncio.TimeoutError as e:
            buffer_size = self._get_write_buffer_size()
            logger.warning(
                f"Stream {self._session_id} send stalled for "
                f"{self.SEND_TIMEOUT_SECONDS}s sending {what} "
                f"(write buffer={buffer_size}B); abandoning the connection"
            )
            transport = self._get_transport()
            if transport is not None:
                transport.abort()  # immediate, does not attempt to flush
            raise APIConnectionError(
                "WebSocket send timeout - connection stalled"
            ) from e
        except (aiohttp.ClientError, ConnectionResetError, OSError) as e:
            # A send can also fail outright (socket reset mid-write, transport
            # torn down between the closed-check and the write). Wrap it:
            # livekit retries only APIError, so a raw ConnectionResetError
            # escaping _run would kill the stream with no retry and no error
            # event.
            raise APIConnectionError(f"WebSocket send failed: {e}") from e

    def _get_transport(self) -> asyncio.Transport | None:
        """
        Reach the asyncio transport underlying the WebSocket, for diagnostics.

        Prefers a public accessor if the installed aiohttp grows one;
        otherwise walks ws._response.connection, which is not public API.
        Used only for observability and the stall-abort - a None here degrades
        logging, never behaviour.
        """
        ws = self._ws
        if ws is None:
            return None

        transport = None
        getter = getattr(ws, "get_transport", None)
        if callable(getter):
            try:
                transport = getter()
            except (AttributeError, RuntimeError):
                transport = None

        if transport is None:
            try:
                connection = ws._response.connection  # type: ignore[attr-defined]
                transport = connection.transport if connection is not None else None
            except (AttributeError, RuntimeError):
                transport = None

        if transport is not None:
            try:
                if transport.is_closing():
                    return None
                return transport  # type: ignore[no-any-return]
            except (AttributeError, RuntimeError):
                transport = None

        if not self._transport_lookup_failed:
            self._transport_lookup_failed = True
            logger.debug(
                f"Stream {self._session_id} cannot reach the WebSocket "
                "transport; write-buffer metrics unavailable for this stream "
                "(aiohttp internals may have changed)"
            )
        return None

    def _get_write_buffer_size(self) -> int:
        """
        Measure the transport write buffer size, for observability only.

        Deliberately NOT used for flow control: backpressure belongs to
        aiohttp, which drains inside send_bytes() using the transport's own
        pause state rather than any absolute byte count.

        Returns:
            Buffer size in bytes, or 0 if it cannot be measured.
        """
        transport = self._get_transport()
        if transport is None:
            return 0
        try:
            return int(transport.get_write_buffer_size())
        except (AttributeError, RuntimeError):
            return 0

    async def _send_audio_chunk(
        self, audio_int16: np.ndarray, *, caller_audio: bool = True
    ) -> None:
        """
        Send an Int16 PCM audio chunk to the WebSocket.

        Args:
            audio_int16: The chunk to write.
            caller_audio: Whether this is the caller's audio and therefore
                counts toward the liveness bound (see
                _check_server_liveness). Only _on_segment_end's synthesized
                endpointing silence sets this False: it is our own audio, so
                injecting it must not move the detector. Every other path -
                frames, processor flushes at boundaries, the tail flush - is
                caller audio by default, so a new send site counts unless it
                deliberately opts out.

        Raises:
            APIConnectionError: The socket is gone or the send stalled. Not
                skippable: silently dropping chunks on a closed socket once
                made a mid-call close look like a clean end of input, so the
                stream "completed" with a truncated transcript.
        """
        if self._ws is None or self._ws.closed:
            raise APIConnectionError(
                "WebSocket closed while sending audio - connection lost"
            )

        audio_bytes = audio_int16.tobytes()
        await self._send_with_timeout(
            self._ws.send_bytes(audio_bytes), "audio chunk"
        )
        self._audio_clock.sent(len(audio_int16), caller_audio=caller_audio)
        if caller_audio:
            # Counted only once the send has actually completed: the bound
            # is about audio the server has received, not audio we queued.
            self._bytes_sent_since_progress += len(audio_bytes)

    async def _recv_results_task(self) -> None:
        """
        Receive transcription results until the server closes the socket.

        No receive watchdog during streaming: the engine is silent while the
        user is silent, and aiohttp's heartbeat already closes the socket on a
        missed pong, which ends this loop. The only bounded wait is the
        post-Done drain in _run.
        """
        assert self._ws is not None
        while True:
            # receive(), not "async for": iterating hides the close message,
            # the only place where the server's text can be read.
            msg = await self._ws.receive()
            if is_close(msg):
                self._server_close = close_of(msg, self._ws)
                break
            # NOTE: the stall budget is deliberately NOT reset here. Arriving
            # frames are classified first, and only an engine transcript
            # counts as progress - see _note_engine_progress.
            if msg.type == aiohttp.WSMsgType.TEXT:
                # The engine acks "Done" with a bare, non-JSON "Done!" text
                # frame, forwarded verbatim by the gateway. Verified live
                # against api-asr.voxist.com (lang=fr): it arrives ~0.1s after
                # Done, immediately behind the last final. The API's own
                # reference client skips it the same way
                # (kroko/bench/asr_bench.py:103, `msg.startswith("Done")`).
                #
                # Two reasons this is handled before the JSON parse. It is not
                # malformed input, so parsing it logged an ERROR on EVERY
                # session; and it is the engine stating it has finished, which
                # is a far better end-of-turn signal than the timers the drain
                # otherwise has to fall back on.
                if msg.data.startswith("Done"):
                    # Latched ONLY once our own "Done" has been written. The
                    # first version latched unconditionally, which meant any
                    # Done-prefixed control frame the engine or gateway
                    # emitted MID-session disarmed the entire post-Done drain
                    # for the attempt: when the real Done went out later, the
                    # drain's first pass returned concluded=True and every
                    # trailing final was dropped. No race in this read:
                    # _done_sent is set by the send task before the frame
                    # this acks can come back over the network, and both
                    # tasks share one event loop.
                    if self._done_sent:
                        self._engine_acked_done = True
                        self._engine_acked_done_at = time.monotonic()
                        logger.debug(
                            f"Stream {self._session_id} engine acked Done"
                        )
                    else:
                        logger.debug(
                            f"Stream {self._session_id} ignoring a "
                            f"Done-prefixed frame before Done was sent "
                            f"({len(msg.data)} characters)"
                        )
                    continue
                try:
                    data = json.loads(msg.data)
                except json.JSONDecodeError as e:
                    # Size and position only: a truncated transcript is
                    # invalid JSON too, and what the caller said never goes
                    # to a log. e.msg is the parser's own fixed text.
                    logger.error(
                        f"Stream {self._session_id} invalid JSON received "
                        f"({len(msg.data)} characters): {e.msg} at {e.pos}"
                    )
                    continue
                await self._process_result(data)
            elif msg.type == aiohttp.WSMsgType.ERROR:
                raise APIConnectionError("WebSocket connection error occurred")

        logger.debug(
            f"Stream {self._session_id} server closed the socket "
            f"({describe_close(*self._server_close)})"
        )

    @property
    def _labels_on(self) -> bool:
        """
        The API said "on" to labels WITH the finals on this connection, and no
        "off" since. Labels that follow a final are thrown away (LiveKit
        cannot attach them), so they must not hold up the end of a session.
        """
        return (
            self._diarize
            and self._diarization_status == "on"
            and self._diarize_with_finals
        )

    def _on_diarization(self, data: dict) -> None:
        """
        The API's answer about speaker labels: the whole state, kept as is.

        Logged once per change, never with the diarize_session (it lets the
        account resume the labelling session). A status the plugin does not
        know counts as "off", as the contract asks.
        """
        if not self._diarize:
            logger.debug(
                f"Stream {self._session_id} ignoring a diarization message: "
                "speaker labels were not asked for"
            )
            return
        status = "on" if data.get("status") == "on" else "off"
        reason = _reason_suffix(data.get("reason"))
        previous = self._diarization_status
        self._diarization_status = status
        if status == "on":
            session = data.get("diarize_session")
            if isinstance(session, str) and session:
                self._diarize_session = session
            self._diarize_with_finals = (
                data.get("diarize_delivery") == DIARIZE_DELIVERY
            )
            if data.get("restarted") is True:
                logger.info(
                    f"Stream {self._session_id} speaker numbers start again: "
                    "the API lost the labelling state, so S1 from now on is "
                    "not the S1 before"
                )
            if previous != "on":
                if not self._diarize_with_finals:
                    logger.warning(
                        f"Stream {self._session_id} speaker labels on, but "
                        "not delivered with the finals: transcripts will "
                        "carry no speakers"
                    )
                else:
                    logger.info(
                        f"Stream {self._session_id} speaker labels on "
                        f"(max_speakers={_count(data.get('max_speakers'))})"
                        f"{reason}"
                    )
            if data.get("saturated") is True:
                logger.info(
                    f"Stream {self._session_id} speaker labels saturated: "
                    "the model has used all the speakers it can tell apart, "
                    "so there may be more people than labels"
                )
            return
        if previous != "off":
            field = data.get("field")
            field_note = (
                f" field={field}"
                if isinstance(field, str) and 0 < len(field) <= 40 and field.isidentifier()
                else ""
            )
            logger.warning(
                f"Stream {self._session_id} speaker labels off{reason}"
                f"{field_note}: transcripts go on without speakers"
            )

    def _note_labels_unanswered(self) -> None:
        """
        Warn once when the API never answered the request for labels.

        The contract bounds the answer at 2.5 s; with none after
        DIARIZE_LABEL_WAIT_SECONDS the API has no live labels (an older
        deployment, or labels switched off there), and finals come without.
        Checked on each transcript rather than by a timer: it only matters
        once there is a transcript to label.
        """
        if (
            not self._diarize
            or self._diarization_status is not None
            or self._diarize_asked_at is None
            or self._diarize_unanswered_warned
        ):
            return
        if time.monotonic() - self._diarize_asked_at < DIARIZE_LABEL_WAIT_SECONDS:
            return
        self._diarize_unanswered_warned = True
        logger.warning(
            f"Stream {self._session_id} the API did not answer the request "
            f"for speaker labels within {DIARIZE_LABEL_WAIT_SECONDS}s: it has "
            "no live labels, so transcripts come without speakers"
        )

    def _label_time_offset(self) -> float:
        """
        What turns a label time into the stream's time.

        The API gives seconds of audio since THIS socket's engine began;
        _audio_clock turns them into seconds of the caller's audio.
        livekit's start_time_offset is the offset a provider's connection
        times take, and livekit moves it itself when a retry opens a new
        connection (by wall clock: 1.8.8 adds the time since the last
        attempt, later releases anchor it on the first frame the attempt
        reads), so it is all this needs.
        """
        offset = getattr(self, "start_time_offset", 0.0)
        if not isinstance(offset, (int, float)) or isinstance(offset, bool):
            return 0.0
        return float(offset)

    def _speaker_turns(self, data: dict) -> list[_SpeakerTurn] | None:
        """
        The speaker turns of a final, or None to emit it whole, unlabelled.

        None when labels were not asked for, when the final has no
        `utterances` (before "on", after "off", an API without labels), and
        whenever the labels cannot be read: the transcript never depends on
        its labels. A turn without `formatted_text` shows nothing - the
        final's text has nothing for those words - but if that leaves no turn
        at all, the whole final goes out unlabelled rather than be lost.
        """
        if not self._diarize:
            return None
        utterances = data.get("utterances")
        if utterances is None:
            return None
        turns: list[_SpeakerTurn] = []
        readable = isinstance(utterances, list)
        for item in utterances if readable else ():
            if not isinstance(item, dict):
                readable = False
                break
            speaker = item.get("speaker")
            shown = item.get("formatted_text")
            if (speaker is not None and not isinstance(speaker, str)) or (
                shown is not None and not isinstance(shown, str)
            ):
                readable = False
                break
            if shown is None or not shown.strip():
                continue
            start = _number(item.get("start"))
            end = _number(item.get("end"))
            if start is None or end is None or end < start:
                # Times come as a pair or not at all: half of one would
                # give an end before its start.
                start = end = None
            turns.append(
                _SpeakerTurn(
                    speaker=speaker or None,
                    text=shown.strip(),
                    start=start,
                    end=end,
                )
            )
        if not readable:
            if not self._unreadable_labels_seen:
                self._unreadable_labels_seen = True
                logger.warning(
                    f"Stream {self._session_id} a final carried speaker "
                    "labels this plugin cannot read; it was given without "
                    "speakers"
                )
            return None
        return turns or None

    @staticmethod
    def _word_metadata(data: dict) -> dict[str, bool] | None:
        """
        {"continues_word": True} when the API says that this text goes on with
        the last word of the final before, else None.

        LiveKit puts a space between two finals whatever they hold, so the
        mark is handed on in SpeechData.metadata for the agent to use. Only a
        real `true` counts: a missing field says nothing about the word.
        """
        if data.get("continues_word") is True:
            return {"continues_word": True}
        return None

    @staticmethod
    def _extract_confidence(data: dict) -> float:
        """
        Server-supplied confidence, hardened like "text" already is.

        `data.get("confidence", 1.0)` only covers a missing key; the gateway
        can send `"confidence": null` (or any non-numeric junk), which would
        flow straight into SpeechData. Anything that is not a real number -
        including bool, which is an int subclass - defaults to 1.0. No string
        parsing, no clamping: boring by design.
        """
        value = data.get("confidence")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return 1.0

    async def _process_result(self, data: object):
        """
        Process a transcription result from Voxist and emit events.

        Voxist Message Format:
            {"type": "partial"|"final", "text": "...", "confidence": 0.95, ...}

        Defensive by design: the gateway can send frames outside that shape
        (it emits pub/sub redirect frames like {"type": "redirect", ...}, and
        valid JSON need not be an object at all). An unexpected frame must
        never crash the receive loop - non-dict frames are ignored at debug,
        and unknown "type" values take the warn path below. "text" handling
        is three-way: a string is the transcript; an ABSENT or NULL text is
        cadence emptiness; a PRESENT-but-non-string text (protocol drift) is
        unreadable transcript content - it denies the drain's quiet check
        and latches a session-scoped known-loss fact, because content nobody
        can decode must fail loudly, never certify a clean empty session.

        Args:
            data: Parsed JSON message from Voxist (any JSON value)
        """
        if not isinstance(data, dict):
            logger.debug(
                f"Stream {self._session_id} ignoring non-object frame: "
                f"{type(data).__name__}"
            )
            return

        msg_type = data.get("type")
        if msg_type == "hotwords":
            # The gateway's answer to our hotwords config:
            # {"type": "hotwords", "accepted": n, "rejected": [...]}. Counts
            # only: the terms are the customer's vocabulary and never go to a
            # log. Not a transcript, so it touches no liveness accounting.
            accepted = data.get("accepted")
            rejected = data.get("rejected")
            reason = _reason_suffix(data.get("reason"))
            # A reason (e.g. too_late: the config reached the gateway after the
            # engine had data) means nothing was boosted: this session runs
            # unbiased, so it is a warning, not routine.
            log = logger.warning if reason else logger.info
            log(
                f"Stream {self._session_id} hotwords: "
                f"accepted={_count(accepted)} rejected={_count(rejected)}{reason}"
            )
            return
        if msg_type == "diarization":
            self._on_diarization(data)
            return
        if msg_type == "speakers":
            # Labels that FOLLOW a final. This plugin asks for them with the
            # finals instead (LiveKit's speaker_id cannot be added to a final
            # already emitted), so one is only seen from an API that did not
            # honour the request; the final went out without speakers.
            logger.debug(
                f"Stream {self._session_id} ignoring a speakers message: "
                "labels that follow a final cannot be attached to it"
            )
            return
        if msg_type == "done":
            # The API's JSON end of session, right behind the engine's
            # "Done!" (which the receive loop already handled). Not a
            # transcript and not unknown.
            self._api_sent_done = self._done_sent
            logger.debug(f"Stream {self._session_id} API sent done")
            return
        is_transcript = msg_type in ("partial", "final")
        if is_transcript:
            self._note_labels_unanswered()

        # "text" is server-supplied: anything that is not a string (absent,
        # null, a number) counts as no text. Extracted before the accounting
        # below because segment tracking needs to know whether the frame
        # carried content, not merely that it arrived.
        raw_text = data.get("text")
        text = raw_text.strip() if isinstance(raw_text, str) else ""

        # Liveness accounting happens here, after classification, because only
        # a transcript frame proves the thing the detector is watching for.
        if is_transcript:
            self._note_engine_progress(is_final=msg_type == "final")
            self._note_segment(
                msg_type, data.get("segment"), has_text=bool(text)
            )

        # Detect start of speech - gated on is_transcript for the same reason
        # the budget above is: a "text" key is a SHAPE, not a meaning. The
        # gateway's redirect frame carries a target that can land in "text",
        # and an error frame can too; latching on either opened a speech turn
        # no transcript would ever close, leaving the caller waiting for an
        # END_OF_SPEECH that only arrives at session teardown.
        # Present-but-unreadable text counts as text here. The quiet stamp
        # exists so only the EMPTY cadence reads as quiet; a "text" field
        # that is present but non-string is protocol drift the plugin cannot
        # interpret, and treating it as emptiness let a drifted engine's
        # traffic manufacture a clean-empty conclusion where the previous
        # behaviour failed loudly. Only a genuinely empty text (absent,
        # null, or "") is cadence.
        malformed_text = raw_text is not None and not isinstance(
            raw_text, str
        )
        if is_transcript and malformed_text:
            # SESSION-scoped and never reset: a transcript whose text the
            # plugin cannot read is transcript content that will never reach
            # the caller, whatever else happens - drift on FINALS concluded
            # the drain through the answered paths (untouched by the quiet
            # check) and was certified clean, and drift seen by a dead
            # attempt left no evidence at all. This latch bars both quiet
            # tiers via the known-loss fact below.
            if not self._unreadable_text_seen_in_session:
                # Once per session, at detection - this is the one place the
                # DRIFT itself is visible. Without it the only artifact was
                # a wedge-flavoured fatal, and on-call escalated against
                # backend availability while the actual cause (a text-field
                # schema change) went unmentioned in every log.
                logger.warning(
                    f"Stream {self._session_id} received a transcript whose "
                    f"'text' is not a string ({type(raw_text).__name__}) - "
                    "protocol drift; that content cannot be delivered and "
                    "the session will not be reported clean"
                )
            self._unreadable_text_seen_in_session = True
        if is_transcript and (text or malformed_text):
            # Any text-bearing transcript proves the engine is mid-speech
            # decode; the drain's quiet check keys on this, never on the
            # empty cadence.
            self._last_text_transcript_at = time.monotonic()
        if is_transcript and not self._speaking and text:
            self._speaking = True
            # Session-scoped and never reset per attempt: text the engine
            # produced is a fact about the SESSION's audio, and a retry must
            # not forget it - _speaking is cleared in _run's finally, which
            # once let a known text loss from a failed attempt take the
            # gate's ambiguous-middle tier on the next one.
            self._text_seen_in_session = True
            logger.debug(f"Stream {self._session_id} speech started")

            self._event_ch.send_nowait(
                SpeechEvent(
                    type=SpeechEventType.START_OF_SPEECH,
                    request_id=self._session_id,
                )
            )

        # Interim results (partial transcription)
        if msg_type == "partial":
            if text and self._config["interim_results"]:
                logger.debug(
                    f"Stream {self._session_id} interim: {len(text)} characters"
                )

                # Set only when the event actually reaches the caller: the
                # drain taxonomy uses this flag to decide that "the text was
                # delivered as interims", which is false with interim_results
                # disabled.
                self._interim_received_this_attempt = True
                event = SpeechEvent(
                    type=SpeechEventType.INTERIM_TRANSCRIPT,
                    request_id=self._session_id,
                    alternatives=[
                        SpeechData(
                            language=self._speech_language,
                            text=text,
                            confidence=self._extract_confidence(data),
                            metadata=self._word_metadata(data),
                        )
                    ],
                )
                self._event_ch.send_nowait(event)

        # Final results (confirmed transcription)
        elif msg_type == "final":
            if text:
                # The length, never the words: they can be a phone number or
                # an e-mail address (CWE-532).
                logger.info(
                    f"Stream {self._session_id} final: {len(text)} characters"
                )

                self._final_received = True
                self._final_received_this_attempt = True
                self._text_finals_this_attempt += 1
                confidence = self._extract_confidence(data)
                turns = self._speaker_turns(data)
                if turns is None:
                    # No labels: the final exactly as before labels existed.
                    alternatives = [
                        SpeechData(
                            language=self._speech_language,
                            text=text,
                            confidence=confidence,
                            metadata=self._word_metadata(data),
                        )
                    ]
                    self._event_ch.send_nowait(
                        SpeechEvent(
                            type=SpeechEventType.FINAL_TRANSCRIPT,
                            request_id=self._session_id,
                            alternatives=alternatives,
                        )
                    )
                else:
                    # One event per speaker turn: SpeechData has one
                    # speaker_id, and a final can hold several speakers.
                    logger.debug(
                        f"Stream {self._session_id} final in {len(turns)} "
                        "speaker turn(s)"
                    )
                    offset = self._label_time_offset()
                    clock = self._audio_clock.caller_seconds
                    for index, turn in enumerate(turns):
                        self._event_ch.send_nowait(
                            SpeechEvent(
                                type=SpeechEventType.FINAL_TRANSCRIPT,
                                request_id=self._session_id,
                                alternatives=[
                                    SpeechData(
                                        language=self._speech_language,
                                        text=turn.text,
                                        confidence=confidence,
                                        speaker_id=turn.speaker,
                                        start_time=(
                                            clock(turn.start) + offset
                                            if turn.start is not None
                                            else 0.0
                                        ),
                                        end_time=(
                                            clock(turn.end) + offset
                                            if turn.end is not None
                                            else 0.0
                                        ),
                                        # Only the first turn touches the
                                        # final before.
                                        metadata=(
                                            self._word_metadata(data)
                                            if index == 0
                                            else None
                                        ),
                                    )
                                ],
                            )
                        )
                # The engine finalizes on a silence, so this is the end of
                # speech as far as it can tell, and turn_detection="stt" waits
                # for exactly this event. Not on an empty final: those are
                # cadence, and one can arrive while somebody is speaking.
                self._terminate_speaking()

        # Server-reported error
        elif msg_type == "error":
            error_msg = data.get("message", "Unknown error")
            logger.error(f"Stream {self._session_id} Voxist error: {error_msg}")
            raise APIConnectionError(f"Voxist error: {error_msg}")

        # Unknown message type
        elif msg_type:
            logger.warning(
                f"Stream {self._session_id} unknown message type: {msg_type}"
            )
