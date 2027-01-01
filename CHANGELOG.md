# Changelog

All notable changes to `livekit-plugins-voxist` are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [Semantic Versioning](https://semver.org/) (pre-1.0: a minor
bump may change behaviour).

## [0.15.0] - 2027-01-02

### Added

- A word that the API sends in two finals ("No", then "n") can be put together:
  when the API marks the second one, its `SpeechData` carries
  `metadata={"continues_word": True}`, on finals and interims. The text does not
  change. The README has an example for your agent. To ask for the mark, the
  connection to the API now always carries `continues_word=true` in its URL. Not
  every version of the API sends the mark yet; without it, everything stays as in
  0.14.0.

## [0.14.0] - 2026-12-29

### Changed

- The audio is no longer sent twice: `stride_overlap_ms` is now 0 by default
  instead of 20, which repeated the last 20 ms of each chunk at the start of the
  next. The text gets more accurate overall. The final text can come a little
  later (up to about half a second) while the stream stays open. Ending the
  input is not affected. `VoxistSTT(stride_overlap_ms=20)` brings the earlier
  behaviour back.

  When to keep the earlier behaviour: if your agent mainly takes e-mail
  addresses over the phone, compare both settings. With `stride_overlap_ms=20`,
  a few words in these addresses can come out better.

## [0.13.0] - 2026-12-24

### Security

- What the caller said no longer reaches this plugin's logs. The first 100
  characters of each final were written at INFO, and the start of interims and
  of frames the plugin could not read at DEBUG; a transcript can hold a phone
  number or an e-mail address. These lines now give a length or a type only.
  0.12.0 and earlier are affected (0.9.0 also wrote the start of every server
  message at INFO). Until you upgrade, set the `livekit.plugins.voxist` logger
  to WARNING **after** importing the plugin: the import resets its level.
  livekit-agents has its own logger, `livekit.agents`, which still writes full
  transcripts at DEBUG.

### Added

- `SessionRefusedError` (package root): the API refused the request itself, for
  example an unsupported language or sample rate. The message quotes the API's
  text.
- `metrics_collected` events: the STT reports the duration of the audio pushed
  to it about every 5 s and at the end of a stream. `enable_metrics` existed and
  did nothing; `enable_metrics=False` switches the events off. They travel
  through the stream as `RECOGNITION_USAGE` events, which have no
  `alternatives`: code that iterates a stream has to check `event.type` first.

### Changed

- `END_OF_SPEECH` now follows each final transcript instead of coming only at the
  end of the stream; the next text sends `START_OF_SPEECH` again. Without it, an
  `AgentSession` with `turn_detection="stt"` did not answer until the stream
  ended. In that mode an agent may now answer too early when someone pauses
  mid-sentence; the README says how to switch that off. Other turn detection
  modes ignore the event.
- LiveKit's resampler, which filters, now converts every input to 16 kHz.
  `sample_rate` is accepted and has no effect. With `sample_rate=48000`, for
  example, sound above 8 kHz used to fold back into the speech.
- The plugin now reads why the API closed a connection, says so in the error,
  and retries only when that can help. Before, every close became "server closed
  the connection before end of input" and was retried.
  - Not retried, one non-recoverable error: key revoked (4401), medical
    transcription not allowed (4403) and account suspended or closed (4423)
    raise `AuthenticationError`; no credit left (4402) raises
    `InsufficientBalanceError`, which was exported but never raised; a refused
    request (1008 with a text, unless the text names a temporary limit) raises
    `SessionRefusedError`. All of them carry `close_code` and `close_reason`.
  - Retried after a pause: too many connections within a minute (1008 without a
    text; 5, 15, then 40 s) and a busy server (1013; 1, 3, then 8 s, or the wait
    the API asks for, up to 60 s; each spread by up to a quarter).
    `conn_options.max_retry` still limits the attempts in a row. When every
    attempt met a busy server, the last error gives the API's reason.
  - With LiveKit's `FallbackAdapter`, that pause also comes before the switch to
    the next provider, and what is said meanwhile does not reach it. Set
    `FallbackAdapter(max_retry_per_stt=0)` to switch at once; every other
    interruption then switches too, instead of being retried here first.
  - Retried when there is audio again: closed after a long time without audio
    (4008).
  - Retried as before: every other close.
- `VoxistSTT(preserve_short_frames=True)`, the new default: mono PCM16 frames
  down to one sample are sent instead of skipped, including a short last frame
  before a flush. 0.12.0 and earlier skipped any frame under 160 bytes (80
  samples) with a "Frame too small" warning. Frames from livekit-agents'
  resampler are larger than that; only producers that push their own odd-sized
  frames change. `preserve_short_frames=False` restores the 160-byte floor.
- `AudioProcessor.buffer` is computed when read instead of copied after every
  frame, so many tiny frames no longer each copy the pending audio.

### Fixed

- The last words of a session are no longer cut off when the engine needs more
  than 0.5 s between two finals at the end, or more than 5 s for the last one
  while it still sends partial results. The stream now ends when the API says it
  is done or closes the connection, else after 5 s without an answer and 30 s at
  most. A self-hosted engine that keeps the connection open can take those 5 s:
  when it does not send `Done!`, or when its last result has no text.
- A stream ends as soon as the API says it is done, also when the connection
  stays open.
- On Python 3.10 and 3.11, a stream could stop for good when its connection
  failed at the moment a piece of audio had just been sent, and closing a stream
  could wait for good. It now reports the error and connects again, and closes.
- Interruptions far apart no longer add up until the stream gives up: a
  connection that outlived the connect timeout and still gets answers from the
  engine starts the count again, also while nobody speaks.
- An error after the end of the audio no longer fails a stream whose transcripts
  were delivered (livekit-agents 1.9). When the last connection returned nothing
  for the speech it was sent, the stream raises `TranscriptLostError`, which says
  what went wrong, also when earlier connections delivered transcripts.
- `stride_overlap_ms` that is negative or not below `chunk_duration_ms` raises
  `ConfigurationError` from `VoxistSTT(...)`. It used to fail in `stream()` and
  leave a connection open.
- A cancelled `wait_for_initialization()` no longer leaves the plugin not ready
  for good.
- A `stream` closed while it was connecting no longer leaves that connection
  open.
- `wait_for_initialization()` and `async with` no longer report a temporary
  refusal (1008 without a text) as a rejected key, which kept the plugin not
  ready for good. A revoked key is now permanent there instead of being checked
  again; an account without credit or suspended can be checked again.

## [0.12.0] - 2026-11-02

### Added

- `VoxistSTT.flush_streams()`: ends the current segment on every live stream
  (`flush()` each one; a stream whose input ended is skipped, and one that fails
  otherwise is logged without stopping the others) and returns how many it
  flushed. Call it from the streams' event loop. livekit-agents never calls `flush()` on an STT stream, so the
  engine finalized only once ~1.2 s of real trailing silence had streamed in; a
  caller calls this at its VAD end of speech to get the final at once.
- `VoxistSTT(flush_silence_seconds=0.4)`: the silence a mid-session `flush()`
  puts on the wire, 0.1 to 3.0 s (`ConfigurationError` otherwise), sent in
  100 ms chunks rounded to the nearest whole chunk (1.25 s sends 1.2 s). The default
  is the 0.4 s every earlier release sent. The engine clocks audio, not wall
  time, so the final comes about that much sooner; about 1.2-1.3 s brings it at
  once on the 32-L streaming models. The injected audio is billed.

### Changed

- `VoxistSTT(hotwords=...)`: the list is now cut to 1000 terms (was 5000) to match
  the gateway's lowered intake cap; terms beyond 1000 are
  dropped client-side, as the gateway would have truncated them anyway.

### Fixed

- The API's `{"type": "done"}` at the end of a session is no longer logged as
  an unknown message type.

## [0.11.1] - 2026-11-02

### Changed

- `VoxistTTS` stall rule: after audio has started, `idle_timeout` now runs only
  from a text the server has not answered with a message since. A quiet input
  (an LLM pausing longer than `idle_timeout` between sentences) is no longer a
  stall, and frames of a long playout keep it alive. A server that dies with
  nothing outstanding is bounded by `end` (`idle_timeout` between server
  messages) or by the socket closing.
- `VoxistTTS` retries a fatal `backend_error` only when its message starts with
  "No slots available" (the server could not take the session). Any other
  `backend_error`, such as a voice-encoding refusal, is permanent. Compatible
  with voxist-tts moving non-capacity failures to `internal_error`, which was
  never retried.
- Packaging: SPDX `license = "MIT"` with `license-files` (PEP 639; needs
  setuptools >= 77.0.3 to build), which removes the setuptools license-table
  deprecation warning; `CHANGELOG.md` is included in the sdist. Internal
  hostnames and the issue-tracker section are dropped from the README.

### Tests

- Frames keep a long playout alive past `idle_timeout`; steady text and a quiet
  input do not trip the stall; each stream gets its own capacity retry;
  `synthesize()` capacity retry; `VoxistTTS` pinned in the public API test.

## [0.11.0] - 2026-11-01

### Changed

- `aiohttp>=3.11` (was 3.10), for `ClientWSTimeout`.
- `livekit-agents>=1.8.8` (was 1.6.0), the tested floor (CI job
  `test-min-livekit`). `VoxistTTS` relies on `SynthesizeStream` replaying its
  buffered input when a retryable error is raised before any audio.

### Added

- `VoxistTTS`: streaming text-to-speech over voxist-tts's
  `/v1/tts/{voice_id}/stream/text` WebSocket (contract version `2026-08-01`,
  `pcm_s16le` at 24 kHz). Text is forwarded as it is pushed and audio is
  emitted as it arrives; on the deployed service a Kyutai voice (`ada`, fr/en)
  starts in about 0.28 s where the REST endpoint takes 1-3.8 s for the whole
  clip. Extra handshake `headers` (Cloudflare Access) are never logged, and a
  redirect is refused rather than followed. Closing the stream closes the
  socket (barge-in). Fatal error frames map to `APIStatusError` with the
  server's `code` and `request_id`; advisories are logged and the session goes
  on. `synthesize()` uses the same socket for one-shot text.
  - Retries: a fatal `backend_error`, or `capacity_exceeded` (the server's
    connection cap, shared with other services, or the OmniVoice worker being
    at capacity: one retry per stream at most),
    before any audio of the stream is retryable (LiveKit replays the text on a
    new socket); every other error, and any error once audio was heard, is not.
    The server's message is in `APIStatusError.body["message"]` (and in the
    error text for `backend_error`, where "No slots available, please retry"
    means the backend could not take the session: usually a full GPU, but
    voxist-tts also uses this text for other submission failures).
    The dial itself retries locally (`conn_options.max_retry`) on a connection
    failure, timeout, 408, 429 or 5xx; the last attempt's error is final.
  - Deadlines: `connect_timeout` per dial; `first_audio_timeout` from the latest
    text sent (an LLM still writing its sentence is not dead air), capped at 3x
    from the first text; once audio has started, `idle_timeout` without a frame
    or a text (a stall); after `end`, `idle_timeout` between server messages;
    the close handshake is bounded by 1 s.
  - After a `text_limit_reached` advisory nothing more is sent; a `done` with
    `limit_reached` or `ignored_messages` is logged as a warning.
  - Plain `http://` / `ws://` base URLs are refused except to a loopback host;
    `.` and `..` are refused as voice ids.
  - `VoxistTTS.check_connection()`: a readiness probe that opens the socket,
    sends the config, listens briefly for a fatal frame and closes, synthesising
    nothing.
- `VoxistSTT(hotwords=[...], hotwords_score=...)`: per-connection decoding
  hotwords (names, brands, streets). Sent as a `{"config": {"hotwords": [...]}}`
  message right after every dial, before any audio, so a retried stream
  repeats them; never persisted by the gateway. Cleaned like the gateway
  does (whitespace, blanks, duplicates, 256-byte terms, 5000 cap). Only
  effective where the deployment has a vocabulary pack for the language.
  The gateway must forward the frame to the engine: it needs
  `KROKO_VOCAB_PACK_DIR` on the pod and, with the language in the URL,
  asr-all with Voxist/asr-all#918 (before it, a config that reached the
  gateway after the engine socket opened was stored but never sent);
  otherwise hotwords are ignored and transcription runs unbiased. The
  gateway's `{"type": "hotwords", ...}` reply is logged as counts only,
  never the terms; a reply carrying a reason (`too_late`: the engine had
  already received data, so nothing was boosted) is logged as a warning.
  A refusal
  (close code 1008) is classified by the stream's receive path, as for any
  other session; the config send itself does not detect it, because aiohttp
  only sets `close_code` once the close frame has been read.

## [0.10.0] - 2026-09-07

The transport was rewritten. Every name exported from the package root in
0.9.x still imports (see *Removed* for the two submodules that changed), but
runtime behaviour changes in ways you should read before upgrading. See
[Upgrading from 0.9.x](https://github.com/voxist/livekit-plugins-voxist#upgrading-from-09x) in the README for the
short version.

### Changed

- **One WebSocket per stream; the connection pool is gone.** The Voxist
  gateway closes every socket after `Done`, so sockets were never reusable.
  Each `stream()` now dials its own socket on demand, with the stream's
  language in the URL.
- **Retries belong to LiveKit.** The plugin no longer runs its own
  reconnect loop. Interruptions surface as `APIConnectionError`, and
  `RecognizeStream` re-attempts them according to `conn_options.max_retry`
  and `retry_interval` on `stream()`. Authentication failures are not
  retried.
- **`flush()` is a segment boundary, `end_input()` ends the session.**
  0.9.x sent `Done` on every `flush()`, which made the gateway close the
  socket after the first VAD turn. `Done` is now sent exactly once, at
  `end_input()`, and a multi-turn conversation runs on a single socket. A
  mid-session `flush()` injects 400 ms of silence so the engine endpoints
  the utterance.
- **Sessions never report success over a lost transcript.** Every attempt
  ends through a single completion gate. When audio was consumed and no
  transcript can be recovered by a retry, the stream raises
  `TranscriptLostError`: one `recoverable=False` error event, then the
  stream stops. Ambiguous endings (a short unanswered tail that a loaded
  engine could still explain) complete with a warning; unbounded silence
  from the engine is fatal.
- **Mid-session stall detection.** Roughly 30 s of caller audio with no
  transcript back raises `APIConnectionError` so LiveKit redials. Silent
  users, quiet speakers and batch senders do not trip it.
- **Bounded input backlog.** More than 120 s of queued audio is dropped,
  oldest first, with a rate-limited warning; `dropped_frames` reports it.
  Dropped audio bars the session from completing as a clean empty one.
- **Process-wide dial throttle.** At most 30 dial attempts per 60 s per
  credential, shared across every `VoxistSTT` in the process. A caller that
  is early waits for its slot rather than failing.
- **Readiness has one definition.** `wait_for_initialization()` and
  `async with` prove WebSocket reachability with one short probe
  (`validate_websocket=True` by default). `InitializationState.COMPLETED`
  now means ready and nothing weaker. A transient failure is re-probed
  after a 30 s cooldown; a rejected key stays failed. `is_ready` is `False`
  after `aclose()`.
- **Fast turn ending.** The engine's `Done!` acknowledgement is recognised
  (0.9.x logged it as invalid JSON on every session), and a turn ends about
  0.5 s after the engine's last post-`Done` final instead of waiting out a
  5 s drain.
- **Emitted language codes are BCP-47.** LiveKit normalises
  `SpeechData.language`, so `fr-medical` is emitted as `fr-MEDICAL`. The raw
  code is still what Voxist receives.
- **`connection_timeout` bounds the token exchange too.** 0.9.x applied it
  to the WebSocket dial only; the HTTPS token exchange had a fixed 10 s
  timeout.
- **Token lifetime comes from the JWT.** Expiry is read from the token's
  `exp` claim instead of an assumed hour.
- **Programming errors are not retried.** `stream()` on a closed plugin,
  and use from a different live event loop, raise `RuntimeError` at the
  call site instead of burning LiveKit's retry budget.
- `livekit-agents>=1.6.0` and `aiohttp>=3.10` are now required (were
  `>=0.8.0` and `>=3.9.0`).

### Added

- `punctuation_mode="Dictated"` on `VoxistSTT` disables the engine's
  automatic punctuation so spoken punctuation is used. French only, and
  requires the gateway's V2 feature flag. Any other value raises
  `ConfigurationError` because the gateway silently ignores it.
- `ssl_context` on `VoxistSTT`, for deployments whose certificate is signed
  by a private CA. Certificate verification is never disabled.
- `validate_websocket` on `VoxistSTT` to make readiness token-only again.
- `TranscriptLostError`, exported from the package root.
- `VoxistSTTStream.dropped_frames`.
- Detection of a lost trailing utterance from the engine's segment
  numbering, reported as a warning on completion.
- A stale cached token rejected at the handshake is refreshed once and the
  dial retried, instead of failing the stream with `AuthenticationError`.

### Fixed

- Audio stopped being sent after roughly 90 to 110 s of a call. A phantom
  write-buffer counter never decayed, crossed its high-water mark and paused
  sending forever. The plugin no longer gates sends on its own byte counts;
  aiohttp's transport flow control owns backpressure, every send is bounded
  by a 5 s timeout, and teardown of a wedged socket is bounded to 1 s.
- The final transcript of every utterance was discarded: the receive task
  was cancelled as soon as `Done` was written.
- A per-stream `language` override was ignored: a pooled socket opened for
  `fr` transcribed with the French engine and labelled the result `en`.
- A result left unread on a pooled socket could be delivered to the next
  stream under its request id.
- Frames longer than the 2 s ring buffer, or over 1 MB, were truncated to
  their tail. They are now sliced and transcribed whole.
- An invalid API key surfaced as a generic `ConnectionError` and was
  retried.
- A `null` or non-numeric `confidence` in an engine frame is reported as
  1.0 on both the interim and final paths.
- The first dropped-frame warning was suppressed on hosts with short uptime.
- Log sanitisation now covers `%`-style arguments and exception tracebacks,
  and the plugin logger no longer forces its own level.
- Every unmapped failure in the token exchange and dial (timeouts, malformed
  JSON, closed session) now maps to `ConnectionError` so LiveKit can retry.

### Deprecated

- `connection_pool_size` and `max_reconnect_attempts` on `VoxistSTT` are
  accepted and ignored. A non-default value logs a warning each time a
  `VoxistSTT` is constructed. The old 1 to 5 range check on
  `connection_pool_size` is gone.
- `ConnectionPoolExhaustedError`, `BackpressureError` and
  `OwnershipViolationError` are never raised. They stay importable from
  where they were (`ConnectionPoolExhaustedError` from the package root, all
  three from `livekit.plugins.voxist.exceptions`) so existing `except`
  clauses keep working; catch `ConnectionError` and `TranscriptLostError`
  instead.

### Removed

- The `livekit.plugins.voxist.connection_pool` module, with `ConnectionPool`.
- `Connection` and `ConnectionState` from `livekit.plugins.voxist.models`.
  Neither was exported from the package root; code that imported them from
  the submodule will fail at import.

## [0.9.1] - 2026-01-13

Last release of the pooled-connection architecture.

### Changed

- Python 3.9 is no longer supported; `requires-python` is `>=3.10`.
- Plugin logging aligned with LiveKit's conventions, with less noise at
  INFO.

## [0.9.0] - 2025-12-16

First PyPI release.

[0.14.0]: https://github.com/voxist/livekit-plugins-voxist/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/voxist/livekit-plugins-voxist/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/voxist/livekit-plugins-voxist/compare/v0.11.1...v0.12.0
[0.11.1]: https://github.com/voxist/livekit-plugins-voxist/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/voxist/livekit-plugins-voxist/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/voxist/livekit-plugins-voxist/compare/0.9.1...v0.10.0
[0.9.1]: https://github.com/voxist/livekit-plugins-voxist/compare/v0.9.0...0.9.1
[0.9.0]: https://github.com/voxist/livekit-plugins-voxist/releases/tag/v0.9.0
