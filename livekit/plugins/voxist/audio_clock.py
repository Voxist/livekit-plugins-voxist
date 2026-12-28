"""From the engine's clock, which counts what we send, to the caller's audio."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass


@dataclass
class _Run:
    """Equal chunks one after the other; a flushed tail or silence is a run of one."""

    sent_at: int  # samples sent before it on this connection
    audio_at: int  # caller samples before it on this connection
    heard: int  # caller samples already sent when it starts
    length: int
    advance: int  # caller samples from one chunk to the next
    count: int = 1


class AudioClock:
    """
    Where a time on one connection falls in the caller's own audio.

    The two differ because every full chunk repeats the last
    ``stride_overlap_ms`` of the one before it (none by default), and because a mid-session
    flush() sends silence the caller never spoke. Speaker-label times come on
    the engine's clock and would run ahead by both.
    """

    def __init__(self, *, sample_rate: int, chunk_samples: int, advance_samples: int):
        self._rate = sample_rate
        self._chunk = chunk_samples
        self._advance = advance_samples
        self._runs: list[_Run] = []
        self._sent = 0
        self._audio_at = 0
        self._heard = 0

    def sent(self, samples: int, *, caller_audio: bool = True) -> None:
        """Note a chunk that went out: full, a flushed tail, or our own silence."""
        if samples <= 0:
            return
        if not caller_audio:
            advance = 0
        elif samples == self._chunk:
            advance = self._advance
        else:
            advance = samples  # a flush leaves nothing to repeat
        last = self._runs[-1] if self._runs else None
        if (
            last is not None
            and caller_audio
            and samples == self._chunk == last.length
            and last.advance == advance
            and last.audio_at + last.count * advance == self._audio_at
        ):
            last.count += 1
        else:
            self._runs.append(
                _Run(self._sent, self._audio_at, self._heard, samples, advance)
            )
        if caller_audio:
            self._heard = max(self._heard, self._audio_at + samples)
        self._sent += samples
        self._audio_at += advance

    def skipped(self, samples: int) -> None:
        """
        Note caller audio that was never sent.

        The up to one chunk of audio still waiting before the gap is taken to
        lie behind it, so times in it are late by the gap. All later times are
        right.
        """
        self._audio_at += samples

    def caller_seconds(self, sent_seconds: float) -> float:
        """The caller's time for a time on the connection. Never goes backwards."""
        at = sent_seconds * self._rate
        index = bisect_right(self._runs, at, key=lambda run: run.sent_at) - 1
        if index < 0:
            return sent_seconds
        run = self._runs[index]
        if run.advance == 0:
            return run.heard / self._rate
        nth = min(int((at - run.sent_at) // run.length), run.count - 1)
        start = run.audio_at + nth * run.advance
        heard = start - run.advance + run.length if nth else run.heard
        into = min(at - run.sent_at - nth * run.length, run.length)
        return max(start + into, heard) / self._rate
