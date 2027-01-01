# LiveKit Plugin for Voxist ASR

Production-ready LiveKit Speech-to-Text plugin for [Voxist](https://voxist.com) automatic speech recognition API.

## Features

- **Real-time streaming:** one WebSocket per stream, dialed on demand, with the
  token exchange pre-fetched at startup so the first dial is not slowed by it
- **Multi-language support:** French, English, German, Italian, Spanish, Dutch, Portuguese, Swedish
- **Production-ready:** retries owned by LiveKit's own `conn_options.max_retry`,
  mapped error taxonomy, comprehensive testing
- **Simple API:** 3-line integration with LiveKit agents

## Installation

```bash
pip install livekit-plugins-voxist
```

## Upgrading from 0.9.x

0.10.0 replaces the connection pool with one WebSocket per stream and hands
retries to LiveKit. Every name the package root exported in 0.9.x still
imports, but three things deserve a check in your code:

1. **Drop `connection_pool_size` and `max_reconnect_attempts`.** Both are
   accepted and ignored, and a non-default value logs a deprecation warning.
   Retries are configured on the stream instead:

   ```python
   from livekit.agents import APIConnectOptions

   stream = stt.stream(conn_options=APIConnectOptions(max_retry=3, retry_interval=2.0))
   ```

2. **Catch `ConnectionError` and `TranscriptLostError`.**
   `ConnectionPoolExhaustedError` (package root) and `BackpressureError` /
   `OwnershipViolationError` (`livekit.plugins.voxist.exceptions`) still
   import but are never raised. `TranscriptLostError` is new: audio was
   consumed and no transcript can be recovered, so the stream ends with one
   non-recoverable error event instead of a fabricated empty result.

3. **Compare `SpeechData.language` case-insensitively.** LiveKit normalises
   it to BCP-47, so `fr-medical` is emitted as `fr-MEDICAL`. The raw code is
   still what Voxist receives.

Everything else is behavioural: one socket per stream, `flush()` marks a
segment and `end_input()` sends `Done` once, and readiness checks probe the
WebSocket path. The full list is in [CHANGELOG.md](https://github.com/voxist/livekit-plugins-voxist/blob/main/CHANGELOG.md).

## Quick Start

```python
from livekit import agents
from livekit.agents import Agent, AgentSession, cli
from livekit.plugins import voxist, openai, elevenlabs

async def entrypoint(ctx: agents.JobContext):
    await ctx.connect()

    session = AgentSession(
        stt=voxist.VoxistSTT(language="fr"),
        llm=openai.LLM(model="gpt-4o-mini"),
        tts=elevenlabs.TTS(),
    )
    await session.start(
        agent=Agent(instructions="Tu es un assistant vocal. Réponds en français."),
        room=ctx.room,
    )

if __name__ == "__main__":
    cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))
```

## Configuration

### Environment Variables

```bash
export VOXIST_API_KEY="voxist_..."
```

The language and the endpoint are set in code, with `language` and `base_url`.

### Advanced Configuration

```python
stt = voxist.VoxistSTT(
    api_key="voxist_...",
    language="fr",
    interim_results=True,
    chunk_duration_ms=100,       # Audio chunk size
    stride_overlap_ms=0,         # End of each chunk sent again with the next; less than chunk_duration_ms
    preserve_short_frames=True,  # Keep PCM16 frames under 160 bytes (False skips them)
    connection_timeout=10.0,     # Bounds the token exchange and the dial
    punctuation_mode=None,       # "Dictated" keeps spoken punctuation (fr only, gateway V2 flag)
    ssl_context=None,            # For a private-CA deployment; verification is never disabled
    validate_websocket=True,     # wait_for_initialization() / async with probe the WebSocket once
    flush_silence_seconds=0.4,   # Silence a mid-session flush() puts on the wire (0.1-3.0 s, 100 ms steps)
    enable_metrics=True,         # Report how much audio you pushed (metrics_collected)
)
```

Push frames at any sample rate: LiveKit resamples them to the 16 kHz the API
takes. `sample_rate` is still accepted and no longer changes anything.

With `enable_metrics=True` (the default), the STT emits LiveKit's
`metrics_collected` event about every 5 s of audio and at the end of a stream.
Its `audio_duration` counts the audio you pushed, without any overlap you set
and without the silence a `flush()` adds. Audio skipped because the connection
could not keep up is not counted.

Frames are kept down to one sample (`preserve_short_frames=True`, the
default), including a short last frame before a flush. Set it to `False` to
restore the earlier behaviour of skipping frames smaller than 160 bytes
(80 samples). Frames from livekit-agents' own resampler are larger than that;
only a producer that pushes its own odd-sized frames is affected.

The audio is sent once. Before 0.14.0, each chunk started with the last 20 ms of
the one before it; without that, the text is more accurate overall. The final
text can come a little later (up to about half a second) while the stream stays
open. Ending the input is not affected. `stride_overlap_ms=20` brings the
earlier behaviour back.

When to keep the earlier behaviour: if your agent mainly takes e-mail addresses
over the phone, compare both settings. With `stride_overlap_ms=20`, a few
words in these addresses can come out better.

### End of speech and turn detection

The stream sends `END_OF_SPEECH` after each final transcript. An `AgentSession`
with `turn_detection="stt"` needs it to know that the user's turn is over.

**An agent in that mode may answer too early when someone pauses
mid-sentence**: the engine finalizes on a short silence, whether or not the
sentence is complete. To switch this off, let something else decide the turn.
LiveKit ignores this event in every other mode:

```python
session = AgentSession(stt=stt, vad=vad, turn_handling={"turn_detection": "vad"}, ...)
```

LiveKit's turn detector model, or `"manual"`, work as well. To stay on `"stt"`
and only wait longer for the user to go on, raise the minimum delay (0.5 s by
default):

```python
turn_handling={"turn_detection": "stt", "endpointing": {"min_delay": 1.5}}
```

### Finalizing at the end of speech

livekit-agents does not call `flush()` on this plugin's streams by itself, so the
engine sends its final only once enough real trailing silence has streamed in:
about 1.2 s after the speech on the 32-L streaming models. When your own VAD sees
the end of speech, `stt.flush_streams()` ends the segment on every live stream at
once: each one sends `flush_silence_seconds` of silence, which the engine decodes
as fast as it arrives, so the final comes about that much sooner.

**Set the agent's delay with it.** Use `min_delay: 0.8`. LiveKit's own default is
0.3 s with its audio turn detector (used unless you choose another
`turn_detection`) and 0.5 s otherwise. With an early final, 0.3 s can end the turn
in the middle of a phone number or a date said with a short pause.

```python
from livekit.agents import AgentSession, inference

stt = voxist.VoxistSTT(
    language="fr",
    flush_silence_seconds=1.3,  # 2.0 with language="fr-medical"
)
session = AgentSession(
    stt=stt,
    vad=inference.VAD(model="silero", min_silence_duration=0.5),
    # llm=..., tts=...
    turn_handling={
        "endpointing": {"min_delay": 0.8},
        "interruption": {"min_words": 1},
    },
)

@session.on("user_state_changed")
def _on_user_state(ev):
    if ev.old_state == "speaking" and ev.new_state == "listening":
        stt.flush_streams()
```

- **When to call it:** about half a second after the last sound, which is what
  `min_silence_duration=0.5` does in the example. Without it, LiveKit's built-in
  detector reports the end of speech after 0.25 s. The sooner you call, the more
  often the call falls into a short pause before the last word. It can then cut
  that word off, and a longer silence does not bring it back. The final also comes
  late more often; if you keep the early call, send 1.7 s for `fr` or 2.2 s for
  `fr-medical`. The cost of 0.5 s: the rest of the agent also learns of the end of
  speech about a quarter of a second later, so replies can start a little later.
  `min_delay` counts from the end of speech, so with these values the final has
  about 0.3 s to arrive after the call. If it often takes longer on your
  connection, raise `min_delay` as well, for example to 1.1; otherwise LiveKit can
  end a turn that already has a final without its last words.
- **How much silence:** about 1.3 s for a final right away, 2.0 s for the medical
  model (`fr-medical`). It goes out in 100 ms chunks, rounded to the nearest whole
  chunk (half to even: 1.25 s sends 1.2 s), and the injected audio is billed.
  Now and then the final still comes a little later, up to about a second, with
  the same words as one that comes right away. A longer silence, such as 2.3 s for
  `fr` or 2.5 s for `fr-medical`, makes a later final rarer. Even after the last
  word, the call can now and then change that word. We tested this in French only.
- **Pauses:** a caller who stops briefly inside a sentence can get two finals for
  it, sometimes with the word next to the stop written twice. LiveKit joins them
  into one turn as long as the caller goes on within the delay. A pause of about 1
  s inside a number usually still ends the turn; a longer `min_delay` keeps more
  of them whole, and every reply starts later.
- **A final with only a full stop:** silence can produce a final that is just
  `"."`. With `min_words: 1`, LiveKit does not let it interrupt a reply the agent
  is preparing or speaking; the `"."` is then put in front of the caller's next
  turn. The cost: the caller's voice alone no longer stops the agent, only a first
  transcribed word does, so keep `interim_results=True`. When the agent is silent,
  the `"."` still becomes a user turn. To give it no reply, raise `StopResponse`
  from your agent (not with `punctuation_mode="Dictated"`, where the caller can
  dictate a full stop):

  ```python
  from livekit.agents import Agent, StopResponse

  class MyAgent(Agent):
      async def on_user_turn_completed(self, turn_ctx, new_message):
          if not any(c.isalnum() for c in new_message.text_content or ""):
              raise StopResponse()
  ```

Call `flush_streams()` from the event loop the streams run on.

### A word that comes in two finals

In French (`fr`), one word can now and then come in two finals: "No", then "n".
LiveKit puts a space between two finals, so the language model would read "No n".
When the API can tell that a final goes on with the last word of the one before,
the plugin sets `metadata={"continues_word": True}` on its `SpeechData` (on interims
too). The text itself stays as it is. Your agent can then put the word together before the
language model reads it:

```python
from collections import deque

from livekit.agents import Agent, stt

class MyAgent(Agent):
    def __init__(self):
        super().__init__(instructions="...")
        self._finals = deque(maxlen=100)  # (text, goes on with the word before)

    async def stt_node(self, audio, model_settings):
        async for ev in Agent.default.stt_node(self, audio, model_settings):
            if (
                isinstance(ev, stt.SpeechEvent)
                and ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT
                and ev.alternatives
                and ev.alternatives[0].text
            ):
                data = ev.alternatives[0]
                mark = (data.metadata or {}).get("continues_word", False)
                self._finals.append((data.text, mark))
            yield ev

    async def on_user_turn_completed(self, turn_ctx, new_message):
        # Other code for this hook goes here: the loop below ends it with `return`.
        finals = list(self._finals)
        said = new_message.text_content
        # Find the finals this turn is made of. Older ones can be left from a turn
        # that was dropped, newer ones can already belong to the next turn.
        for start in range(len(finals)):
            for end in range(start + 1, len(finals) + 1):
                turn = finals[start:end]
                if " ".join(text for text, _ in turn) == said:
                    joined = turn[0][0]
                    for text, mark in turn[1:]:
                        joined += text if mark else " " + text
                    new_message.content = [joined]
                    self._finals = deque(finals[end:], maxlen=100)
                    return
```

- This works when both pieces have come as finals in the same turn, so mostly when
  the caller goes on speaking. If the caller says one word and stops, the turn can end before the
  second piece comes.
- If LiveKit has already started a reply on the text with the space, it drops that
  reply and starts again, so this one comes a little later.
- The transcript events of the session still show the two pieces. Realtime models
  that listen to the audio themselves do not use this text.
- With an `stt_node` of its own, an agent opens a new connection to the API when it
  takes over from another agent; LiveKit keeps the old one only when both agents use
  the default `stt_node`.
- The API you use may not send the mark yet. Without it, nothing changes.
- A missing mark says nothing: it does not mean that a new word begins. For example,
  a word can come without it when its first piece was written as a number ("7", then
  "embre" for "septembre").

## Text-to-Speech (`VoxistTTS`)

Streaming synthesis over voxist-tts's text-streaming WebSocket,
`/v1/tts/{voice_id}/stream/text` (the protocol is in voxist-tts
`docs/tts-websocket-contract.md`). Text is forwarded as the LLM produces it and
audio comes back as 80 ms PCM16 frames at 24 kHz, so a Kyutai voice starts
speaking about 0.3 s after its first text instead of after the whole clip.

```python
from livekit.plugins import voxist

tts = voxist.VoxistTTS(
    base_url="https://tts.example.com",
    voice_id="ada",
    language="fr",
    # e.g. a Cloudflare Access service token; sent on the handshake only, never logged
    headers={"CF-Access-Client-Id": "...", "CF-Access-Client-Secret": "..."},
)
session = agents.AgentSession(stt=..., llm=..., tts=tts)
```

- One socket per segment, dialed when the stream starts so the handshake overlaps
  the LLM's first token. `flush()` / `end_input()` send `end` and wait for `done`.
- Barge-in: closing the stream closes the socket, which frees the server slot.
- `connect_timeout` (per dial; `conn_options.max_retry` local retries on a
  connection failure, 408, 429 or 5xx), `first_audio_timeout` (latest text to
  first audio) and `idle_timeout` (between server messages after `end`).
- Only a `backend_error` frame, or one `capacity_exceeded` per stream, before any
  audio reaches LiveKit as retryable (it replays the text on a new socket);
  nothing already heard is ever spoken twice. `capacity_exceeded` comes from the
  connection cap and from the OmniVoice worker being at capacity.
  `body["message"]` carries the server's text; "No slots available, please
  retry" means the backend could not take the session: usually a full GPU, but
  voxist-tts also uses this text for other submission failures.
- First audio is also capped at 3 x `first_audio_timeout` from the first text,
  and a stall after audio started (no frame, no text for `idle_timeout`) fails.
- A redirect on the handshake is refused, never followed: it would carry the
  credentials to another URL. Plain `http`/`ws` is accepted for loopback only.
- `await tts.check_connection()` opens the socket, sends the config and closes,
  raising on a refusal: a readiness probe of the streaming path.

## Supported Languages

| Code | Language |
|------|----------|
| `fr`, `fr-FR` | French |
| `en`, `en-US` | English |
| `de`, `de-DE` | German |
| `it` | Italian |
| `es` | Spanish |
| `nl`, `nl-NL` | Dutch |
| `pt` | Portuguese |
| `sv` | Swedish |

## Performance

- **Latency:** < 300ms end-to-end (95th percentile)
- **Startup:** the WebSocket token is pre-fetched at construction, so the first
  stream's dial does not pay for the HTTPS token exchange
- **Recovery:** retries are LiveKit's, governed by `conn_options.max_retry` and
  `retry_interval` on `stream()`; a session whose audio was consumed with no
  transcript raises `TranscriptLostError` rather than faking success
- **Refusals:** a revoked key or a suspended account (`AuthenticationError`), no
  credit left (`InsufficientBalanceError`) and a request the API refuses
  (`SessionRefusedError`) end the stream at once with the reason. A busy server
  or too many connections within a minute are retried after a pause, from one
  second to about a minute
- **With LiveKit's `FallbackAdapter`:** set `max_retry_per_stt=0`. The adapter
  otherwise retries Voxist once, after that pause, before it switches to the
  next provider, and what is said meanwhile does not reach that provider. With
  0, any other interruption switches at once too
- **Memory:** < 50MB per agent instance
- **CPU:** < 10% for audio processing

## Documentation

- **Changelog:** [CHANGELOG.md](https://github.com/voxist/livekit-plugins-voxist/blob/main/CHANGELOG.md)
- **API Reference:** the `VoxistSTT` constructor docstring documents every parameter
- **Examples:** See `examples/` directory

## Local Development with Docker

### 1. Setup Python Environment

```bash
# Create virtual environment
python -m venv .venv

# Activate (macOS/Linux)
source .venv/bin/activate

# Activate (Windows)
.venv\Scripts\activate

# Install package with dev dependencies
pip install -e ".[dev]"
```

### 2. Start LiveKit Server

```bash
docker run --rm -p 7880:7880 -p 7881:7881 -p 7882:7882/udp \
    livekit/livekit-server \
    --dev \
    --bind 0.0.0.0
```

The server runs with development keys:
- **API Key:** `devkey`
- **API Secret:** `secret`

### 3. Install LiveKit CLI

```bash
# macOS
brew install livekit-cli

# Linux
curl -sSL https://get.livekit.io/cli | bash

# Or download from: https://github.com/livekit/livekit-cli/releases
```

### 4. Generate Access Token

```bash
# Generate token for a test room
livekit-cli create-token \
    --api-key devkey \
    --api-secret secret \
    --join --room test-room \
    --identity user1 \
    --valid-for 24h
```

### 5. Expose with ngrok (for external access)

To test from external devices or meet.livekit.io (which requires HTTPS):

```bash
# Install ngrok: https://ngrok.com/download
# Then expose LiveKit server
ngrok http 7880
```

Note the ngrok URL (e.g., `https://xxxx.ngrok-free.app`)

### 6. Test with meet.livekit.io

1. Go to [meet.livekit.io](https://meet.livekit.io)
2. Click **"Custom Server"**
3. Enter:
   - **LiveKit URL:** `wss://xxxx.ngrok-free.app` (use your ngrok URL with `wss://`)
   - **Token:** *(paste the token from step 3)*
4. Click **"Connect"**

> **Note:** For local testing without ngrok, use `ws://localhost:7880`

### 7. Run the Agent

```bash
# Set environment variables
export LIVEKIT_URL=ws://localhost:7880
export LIVEKIT_API_KEY=devkey
export LIVEKIT_API_SECRET=secret
export VOXIST_API_KEY=your_voxist_api_key

# Run the agent
python examples/simple_transcription.py dev
```

The agent will connect to the room and transcribe audio from participants.

## License

MIT - See [LICENSE](LICENSE) file

## Support

- **Issues:** https://github.com/voxist/livekit-plugins-voxist/issues
- **Voxist API:** https://api-asr.voxist.com/docs
- **LiveKit:** https://docs.livekit.io
