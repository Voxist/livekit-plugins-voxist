"""Preserve valid sub-5 ms PCM16 frames by default; False restores the 160-byte floor."""

import asyncio
from unittest.mock import patch

import numpy as np
import pytest

from livekit import rtc
from livekit.plugins.voxist.audio_processor import MAX_FRAME_SIZE_BYTES, AudioProcessor
from livekit.plugins.voxist.exceptions import ConfigurationError
from livekit.plugins.voxist.stream import VoxistSTTStream
from livekit.plugins.voxist.stt import VoxistSTT


@pytest.mark.parametrize("flag", [None, 0, 1, "False"])
def test_require_boolean(flag):
    with pytest.raises(ConfigurationError):
        VoxistSTT(api_key="test", preserve_short_frames=flag)
    with pytest.raises(TypeError):
        AudioProcessor(preserve_short_frames=flag)


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 48000])
def test_fragmentation_does_not_change_resampled_packets(rate):
    source = np.arange(rate // 5 + 1, dtype=np.int16)

    def packets(parts):
        processor = AudioProcessor(
            sample_rate=rate, stride_overlap_ms=0, preserve_short_frames=True
        )
        output = [c for part in parts for c in processor.process_audio_frame(part.tobytes())]
        output.extend(processor.flush())
        assert processor.flush() == []
        return [c.tobytes() for c in output]

    full = packets([source])
    assert full == packets(np.split(source, [1, 41, rate // 10 + 2, len(source) - 1]))
    assert len(full) == 3 and full[-1][:2] == source[-1:].tobytes()


def test_preservation_keeps_size_and_alignment_guards():
    processor = AudioProcessor(preserve_short_frames=True)
    for size in (0, 1, 3, 159, 161):
        assert processor.process_audio_frame(bytes(size)) == []
    with pytest.raises(ValueError):
        processor.process_audio_frame(bytes(MAX_FRAME_SIZE_BYTES + 2))
    assert processor.flush() == []


@pytest.mark.parametrize(
    "options", [{}, {"preserve_short_frames": False}, {"preserve_short_frames": True}]
)
@pytest.mark.parametrize("overlap", [0, 20])
def test_stream_preserves_short_interior_and_final_frames(options, overlap):
    class Sink:
        closed = False

        def __init__(self):
            self.events = []

        async def send_bytes(self, data):
            self.events.append(data)

        async def send_str(self, data):
            self.events.append(data)

    # Construct outside the event loop to avoid prewarming a connection.
    client = VoxistSTT(api_key="test", stride_overlap_ms=overlap, **options)
    sink = Sink()
    parts = [bytes([i]) * (2 * n) for i, n in enumerate((1600, 79, 80, 320, 1))]

    async def drive():
        stream = client.stream()
        stream._ws = sink
        try:
            for data in parts:
                stream.push_frame(rtc.AudioFrame(data, 16000, 1, len(data) // 2))
            stream.flush()
            stream.end_input()
            await stream._task
        finally:
            await stream.aclose()
            await client.aclose()

    with patch.object(VoxistSTTStream, "_run", VoxistSTTStream._send_audio_task):
        asyncio.run(drive())

    keep = options.get("preserve_short_frames", True)
    pcm = b"".join(p for p in parts if keep or len(p) >= 160)
    assert sink.events == [pcm[:3200], pcm[3200 - 32 * overlap :], "Done"]
