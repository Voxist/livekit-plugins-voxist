"""
LiveKit STT and TTS plugin for Voxist (ASR streaming, TTS streaming).

Features:
- One WebSocket per stream, aligned with the gateway's session protocol
- Support for 8+ languages including French medical
- Automatic text2num and medical units processing
- Reliability owned by livekit's own retry (conn_options.max_retry)

Example:
    from livekit import agents
    from livekit.plugins import voxist

    async def entrypoint(ctx: agents.JobContext):
        stt = voxist.VoxistSTT(language="fr-medical")
        session = agents.AgentSession(stt=stt, llm=..., tts=...)
        await session.start(agent=agents.Agent(instructions=...), room=ctx.room)

Deprecated exception names:
    ConnectionPoolExhaustedError is a pool-era name that nothing raises any
    more; it is still exported so existing `except` clauses keep importing.
    Catch ConnectionError instead. Two further pool-era names,
    BackpressureError and OwnershipViolationError, remain importable from
    livekit.plugins.voxist.exceptions but are not raised either. Each class's
    docstring names what replaced it.
"""

from .exceptions import (
    AuthenticationError,
    ConfigurationError,
    ConnectionError,
    ConnectionPoolExhaustedError,
    InitializationError,
    InsufficientBalanceError,
    LanguageNotSupportedError,
    SessionRefusedError,
    TranscriptLostError,
    VoxistError,
)
from .stt import InitializationState, VoxistSTT
from .tts import VoxistTTS
from .version import __version__

__all__ = [
    "VoxistSTT",
    "VoxistTTS",
    "InitializationState",
    "__version__",
    "VoxistError",
    "AuthenticationError",
    "InsufficientBalanceError",
    "SessionRefusedError",
    "ConnectionError",
    "TranscriptLostError",
    # Deprecated, never raised; exported so existing user code still imports.
    "ConnectionPoolExhaustedError",
    "LanguageNotSupportedError",
    "ConfigurationError",
    "InitializationError",
]
