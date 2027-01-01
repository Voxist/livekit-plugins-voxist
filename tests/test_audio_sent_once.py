"""What reaches the API: every sample once, or with the overlap when it is set."""

import numpy as np
import pytest

from livekit import rtc
from livekit.plugins.voxist import VoxistSTT
from livekit.plugins.voxist.audio_processor import AudioProcessor
from livekit.plugins.voxist.models import DEFAULT_CONFIG

from .test_review_findings import Server, listen, wait_until

pytestmark = pytest.mark.no_auto_mock_token

SILENCE = np.zeros(6400, dtype=np.int16)  # what a flush() in mid-session adds


def noise(samples):
    """No two stretches are alike, and no sample is zero as in our silence."""
    values = np.random.default_rng(7).integers(1, 20000, samples)
    return values.astype(np.int16)


def with_overlap(pcm):
    """Chunks of 1600 samples that start 1280 apart, then what is left."""
    parts, start = [], 0
    while len(pcm) - start >= 1600:
        parts.append(pcm[start : start + 1600])
        start += 1280
    return np.concatenate([*parts, pcm[start:]])


async def wire(steps, *, rate=16000, frame=None, **options):
    """Push each array of `steps`, flush() between them; return what was sent."""

    async def handler(s, n):
        await s.until_done()
        await s.final("x")
        await s.finish()

    frame = frame or rate // 50
    async with Server(handler) as server:
        stt = server.stt(**options)
        stream = stt.stream()
        for i, pcm in enumerate(steps):
            if i:
                stream.flush()
            for at in range(0, len(pcm), frame):
                part = pcm[at : at + frame]
                stream.push_frame(rtc.AudioFrame(part.tobytes(), rate, 1, len(part)))
        stream.end_input()
        await listen(stream)
        await stt.aclose()
        assert server.dials == 1
        return np.frombuffer(bytes(server.audio[0]), dtype=np.int16)


def resampled(pcm, rate):
    """The same 20 ms frames through LiveKit's resampler alone."""
    resampler = rtc.AudioResampler(
        input_rate=rate, output_rate=16000, quality=rtc.AudioResamplerQuality.HIGH
    )
    out = []
    for at in range(0, len(pcm), rate // 50):
        part = pcm[at : at + rate // 50]
        out += resampler.push(rtc.AudioFrame(part.tobytes(), rate, 1, len(part)))
    out += resampler.flush()
    return np.concatenate([np.frombuffer(f.data, dtype=np.int16) for f in out])


def test_the_default_repeats_nothing():
    assert VoxistSTT(api_key="k")._config["stride_overlap_ms"] == 0
    assert AudioProcessor().advance_samples == AudioProcessor().chunk_samples
    assert DEFAULT_CONFIG["stride_overlap_ms"] == 0


# Shorter than a chunk, exactly one or several, one sample more or less.
LENGTHS = [1, 159, 1599, 1600, 1601, 3200, 8000, 16001]


@pytest.mark.parametrize("length", LENGTHS)
async def test_every_sample_is_sent_once_up_to_the_end(length):
    pcm = noise(length)
    np.testing.assert_array_equal(await wire([pcm]), pcm)


@pytest.mark.parametrize("frame", [1, 80, 160, 441, 1600, 5000])
async def test_the_size_of_the_frames_does_not_matter(frame):
    pcm = noise(4000)
    np.testing.assert_array_equal(await wire([pcm], frame=frame), pcm)


@pytest.mark.parametrize("before", [1, 1600, 1700, 3200])
async def test_every_sample_is_sent_once_around_a_flush(before):
    pcm = noise(before + 5000)
    sent = await wire([pcm[:before], pcm[before:]])
    np.testing.assert_array_equal(
        sent, np.concatenate([pcm[:before], SILENCE, pcm[before:]])
    )


@pytest.mark.parametrize("rate", [8000, 22050, 24000, 44100, 48000])
async def test_every_sample_is_sent_once_at_other_rates(rate):
    pcm = noise(rate)  # one second
    expected = resampled(pcm, rate)
    assert len(expected) == pytest.approx(16000, abs=20)
    # Not exact: LiveKit's resampler alone can give samples that differ by up to
    # 2 between two runs on the same input. A lost or repeated sample would shift
    # this noise and differ by thousands.
    np.testing.assert_allclose(await wire([pcm], rate=rate), expected, rtol=0, atol=3)


@pytest.mark.parametrize("length", LENGTHS)
async def test_an_overlap_of_20_ms_can_still_be_set(length):
    pcm = noise(length)
    sent = await wire([pcm], stride_overlap_ms=20)
    np.testing.assert_array_equal(sent, with_overlap(pcm))


@pytest.mark.parametrize(
    "overlap, sizes", [(0, [1600, 1600, 800]), (20, [1600, 1600, 1440])]
)
async def test_a_chunk_goes_out_as_soon_as_it_is_full(overlap, sizes):
    got = []

    async def handler(s, n):
        async for msg in s.ws:
            if msg.data == "Done":
                break
            got.append(len(msg.data) // 2)
        await s.final("x")
        await s.finish()

    async with Server(handler) as server:
        stt = server.stt(stride_overlap_ms=overlap)
        stream = stt.stream()
        pcm = noise(4000)
        stream.push_frame(rtc.AudioFrame(pcm.tobytes(), 16000, 1, len(pcm)))
        await wait_until(lambda: len(got) == 2)  # before the input ends
        stream.end_input()
        await listen(stream)
        await stt.aclose()
    assert got == sizes


async def test_an_overlap_starts_again_after_a_flush():
    pcm = noise(7000)
    sent = await wire([pcm[:3000], pcm[3000:]], stride_overlap_ms=20)
    np.testing.assert_array_equal(
        sent, np.concatenate([with_overlap(pcm[:3000]), SILENCE, with_overlap(pcm[3000:])])
    )
