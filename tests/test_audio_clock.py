"""The engine's clock against the caller's audio, checked on the real chunks."""

import numpy as np
import pytest

from livekit.plugins.voxist.audio_clock import AudioClock
from livekit.plugins.voxist.audio_processor import AudioProcessor

RATE = 16000


def send(overlap_ms, steps):
    """
    Cut `steps` (samples to push, or "flush") as a stream does.

    Every sample carries its own number, so the wire itself says which caller
    sample was sent where; -1 is silence of ours.
    """
    processor = AudioProcessor(stride_overlap_ms=overlap_ms)
    clock = AudioClock(
        sample_rate=RATE,
        chunk_samples=processor.chunk_samples,
        advance_samples=processor.advance_samples,
    )
    wire, pushed = [], 0

    def out(chunks):
        for chunk in chunks:
            wire.extend(chunk.tolist())
            clock.sent(len(chunk))

    for step in steps:
        if isinstance(step, tuple):  # ("skip", samples)
            pushed += step[1]
            clock.skipped(step[1])
        elif step == "flush":
            out(processor.flush())
            wire.extend([-1] * 4000)
            clock.sent(1600, caller_audio=False)
            clock.sent(2400, caller_audio=False)
        else:
            audio = np.arange(pushed, pushed + step, dtype=np.int16)
            pushed += step
            out(processor.process_audio_frame(audio.tobytes()))
    return clock, wire


@pytest.mark.parametrize("overlap_ms", [0, 20, 50, 80])
@pytest.mark.parametrize(
    "steps",
    [
        [160] * 150,
        [16000],
        [5000, "flush", 7000],
        [1600, "flush", 1600, "flush", "flush", 4321],
        ["flush", 333, "flush", 9000, "flush"],
    ],
)
def test_every_sent_sample_maps_to_the_caller_sample_it_is(overlap_ms, steps):
    clock, wire = send(overlap_ms, steps)
    heard = 0  # caller samples sent so far
    for position in range(len(wire)):
        # A repeated sample, or silence, is no later than what was heard.
        expected = max(wire[position], heard)
        assert round(clock.caller_seconds(position / RATE) * RATE) == expected, position
        heard = max(heard, wire[position] + 1)


def test_a_time_past_the_end_stays_at_the_end():
    clock, _ = send(20, [16000])
    end = clock.caller_seconds(1000)
    assert 0.9 < end <= 1.0


def test_audio_that_was_never_sent_still_counts():
    """Half a second lost in the middle: what follows is that much later."""
    clock, wire = send(20, [8000, ("skip", 8000), 8000])
    for position in [*range(0, 7000), *range(len(wire) - 6000, len(wire) - 1600)]:
        time = round(clock.caller_seconds(position / RATE) * RATE)
        assert 0 <= time - wire[position] <= 320, position


def test_no_audio_sent_leaves_the_time_alone():
    clock = AudioClock(sample_rate=RATE, chunk_samples=1600, advance_samples=1280)
    clock.sent(0)
    assert clock.caller_seconds(1.5) == 1.5


def test_steady_audio_keeps_one_record():
    clock, _ = send(20, [1600] * 20)
    assert len(clock._runs) == 1
