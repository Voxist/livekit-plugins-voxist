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
# Required
export VOXIST_API_KEY="voxist_..."

# Optional
export VOXIST_BASE_URL="wss://api-asr.voxist.com/ws"
export VOXIST_LANGUAGE="fr"
```

### Advanced Configuration

```python
stt = voxist.VoxistSTT(
    api_key="voxist_...",
    language="fr",
    sample_rate=16000,
    interim_results=True,
    chunk_duration_ms=100,       # Audio chunk size
    stride_overlap_ms=20,        # Chunk overlap for accuracy
    connection_timeout=10.0,     # Bounds the token exchange and the dial
    punctuation_mode=None,       # "Dictated" keeps spoken punctuation (fr only, gateway V2 flag)
    ssl_context=None,            # For a private-CA deployment; verification is never disabled
    validate_websocket=True,     # wait_for_initialization() / async with probe the WebSocket once
    flush_silence_seconds=0.4,   # Silence a mid-session flush() puts on the wire (0.1-3.0 s, 100 ms steps)
    diarize=False,               # Speaker labels on finals (see below); off by default
    max_speakers=None,           # With diarize: 1-8 speakers to tell apart
)
```

### Finalizing at the end of speech

livekit-agents never calls `flush()` on the STT stream, so the engine sends its
final only once enough real trailing silence has streamed in: about 1.2 s after
the speech on the 32-L streaming models. When your own VAD sees the end of
speech, `stt.flush_streams()` ends the segment on every live stream at once:
each one sends `flush_silence_seconds` of silence, which the engine decodes as
fast as it arrives, so the final comes about that much sooner. Size it to the
engine (about 1.2-1.3 s for a final right away); the injected audio is billed.
The silence goes out in 100 ms chunks, rounded to the nearest whole chunk (half
to even: 1.25 s sends 1.2 s). Call `flush_streams()` from the event loop the
streams run on.

```python
stt = voxist.VoxistSTT(language="fr", flush_silence_seconds=1.3)

@session.on("user_state_changed")
def _on_user_state(ev):
    if ev.old_state == "speaking" and ev.new_state == "listening":
        stt.flush_streams()
```

### Speaker labels

For one microphone or one mixed track with several people on it (a meeting
room, a consultation, a call recording played into a room), `diarize=True` says
who spoke each part of a final. It is off by default, and a session without it
is exactly what it was before the option existed.

**A room with one track per participant doesn't need it**, nor does a voice
agent: each track already has one speaker, and LiveKit already knows who it
is. Leave it off there.

```python
stt = voxist.VoxistSTT(language="fr", diarize=True, max_speakers=2)

async for ev in stream:
    if ev.type == SpeechEventType.FINAL_TRANSCRIPT:
        alt = ev.alternatives[0]
        print(alt.speaker_id, alt.start_time, alt.end_time, alt.text)  # "S1" 0.64 3.0 "Bonjour, Madame, ..."
```

- One final can hold several speakers, so it is given as **one
  `FINAL_TRANSCRIPT` per speaker turn**, each with `speaker_id` (`"S1"` to
  `"S8"`, in order of first appearance; `None` where the speaker isn't known),
  `start_time` and `end_time` (the API's times plus LiveKit's
  `start_time_offset`, which LiveKit moves on a reconnect; a `flush()` adds
  its `flush_silence_seconds` of silence to that clock), and the turn's
  text. Partials carry no speaker.
- Each final is held until its speakers are known: at most 3 s, usually much
  less. The end of a session also waits for the API's last labels (at most 3 s
  more) instead of stopping 0.5 s after the last final.
- `max_speakers` (1 to 8) is the most speakers to tell apart; a further voice
  gets the number of the nearest one. `max_speakers=2` keeps a two-person call
  to `S1` and `S2`, so a cough isn't a third speaker.
- If the stream reconnects, the plugin asks to keep the same speaker numbers.
  When the API can't, the numbers start again and the log says so: from then
  on `S1` is not the `S1` before.
- Labels never cost the transcript. If the account has no live labels, if the
  API doesn't answer the request within 3 s, or if labelling stops during the
  session, finals come without speakers and a warning is logged once.

Live speaker labels need an API and an account that have them; elsewhere the
option has no effect beyond that warning.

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
