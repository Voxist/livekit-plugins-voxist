"""What a WebSocket close from the Voxist API means, and what to do about it."""

from __future__ import annotations

import asyncio
import re
from typing import Any

import aiohttp

from .exceptions import (
    AuthenticationError,
    InsufficientBalanceError,
    SessionRefusedError,
    VoxistError,
)

KEY_REFUSED = 4401
NO_CREDIT = 4402
MEDICAL_NOT_ALLOWED = 4403
ACCOUNT_SUSPENDED = 4423
IDLE = 4008
POLICY = 1008
TRY_LATER = 1013

# Refusals that no retry and no re-probe can change.
FINAL_ERRORS = (AuthenticationError, InsufficientBalanceError, SessionRefusedError)

# Seconds to wait before dialing again after the 1st, 2nd, ... busy answer in a
# row; the last value repeats. The account's connection limit counts one
# minute, so its three pauses (livekit's default max_retry) add up to one.
BUSY_PAUSES = (1.0, 3.0, 8.0)
CONNECTION_LIMIT_PAUSES = (5.0, 15.0, 40.0)
MAX_REQUESTED_PAUSE = 60.0

_CLOSE_TYPES = (
    aiohttp.WSMsgType.CLOSE,
    aiohttp.WSMsgType.CLOSING,
    aiohttp.WSMsgType.CLOSED,
)
_RETRY_IN = re.compile(r"retry in (\d{1,4}) ?s\b")
_KEY_WORDS = re.compile(r"\b(api key|token|credentials?)\b", re.IGNORECASE)
_CREDIT_WORDS = re.compile(r"\b(balance|credits?)\b", re.IGNORECASE)


def is_close(msg: aiohttp.WSMessage) -> bool:
    """Whether a received message is the end of the socket."""
    return msg.type in _CLOSE_TYPES


def close_of(msg: aiohttp.WSMessage, ws: Any) -> tuple[int | None, str | None]:
    """
    The code and text of a close message.

    Only the CLOSE frame itself carries the text. For a socket that ended
    without one the text is None ("not known"), never "" ("none was sent").
    """
    if msg.type == aiohttp.WSMsgType.CLOSE and isinstance(msg.data, int):
        # aiohttp reports a frame without a code as 0.
        return msg.data or None, " ".join(str(msg.extra or "").split())
    code = getattr(ws, "close_code", None)
    return (code if isinstance(code, int) else None), None


async def read_close(ws: Any, timeout: float) -> tuple[int | None, str | None]:
    """
    The close behind a send that failed: it is waiting, unread, on the socket.

    For a socket nobody else reads. Never raises for a dead socket.
    """
    try:
        msg = await asyncio.wait_for(ws.receive(), timeout=timeout)
    except (asyncio.TimeoutError, aiohttp.ClientError, OSError, RuntimeError):
        return None, None
    return close_of(msg, ws) if is_close(msg) else (None, None)


def describe_close(code: int | None, reason: str | None) -> str:
    """'close code 4402: credit_limit_reached', without what is not known."""
    if code is None:
        return "no close code"
    return f"close code {code}: {reason}" if reason else f"close code {code}"


def final_error(code: int | None, reason: str | None) -> VoxistError | None:
    """
    The error for a close that another attempt cannot fix, or None to try again.

    Args:
        code: The close code, None when the socket died without one.
        reason: The text beside it. "" means the API sent none; None means it
            could not be read. Only 1008 needs the text: it stands for a
            refused request, except without one (see redial_pause).
    """
    seen = describe_close(code, reason)
    if code == KEY_REFUSED:
        return AuthenticationError(
            f"The Voxist API key was revoked or is no longer valid ({seen}). "
            "Create a new VoxistSTT with a valid key."
        )
    if code == NO_CREDIT:
        return InsufficientBalanceError(
            "The Voxist account has used up its credit or reached its credit "
            f"limit ({seen}). Add credit, then start a new session."
        )
    if code == MEDICAL_NOT_ALLOWED:
        return AuthenticationError(
            "This Voxist account is not allowed to use medical transcription "
            f"({seen}). Contact Voxist, or use a language that is not medical."
        )
    if code == ACCOUNT_SUSPENDED:
        return AuthenticationError(
            f"The Voxist account is suspended or closed ({seen}). Contact Voxist."
        )
    if code == POLICY and reason and not reason.startswith("Too many refused finalize"):
        if _KEY_WORDS.search(reason):
            return AuthenticationError(f"The Voxist API refused the key ({seen}).")
        if _CREDIT_WORDS.search(reason):
            return InsufficientBalanceError(
                f"The Voxist API refused the account's credit ({seen})."
            )
        return SessionRefusedError(
            f"The Voxist API refused this session: {reason} (close code {code}). "
            "The same request would be refused again, so it is not retried."
        )
    return None


def retry_message(code: int | None, reason: str | None) -> str:
    """What the customer reads for a close that is worth another attempt."""
    seen = describe_close(code, reason)
    if code == POLICY and reason == "":
        return (
            f"The Voxist API closed the connection without giving a reason ({seen}). "
            "This is usually temporary: too many connections opened within a "
            "minute for this account"
        )
    if code == TRY_LATER:
        return f"The Voxist API cannot take this session right now ({seen})"
    if code == IDLE:
        return (
            "The Voxist API closed the connection after a long time without "
            f"audio ({seen}); a new one is opened when there is audio again"
        )
    return f"server closed the connection before end of input ({seen})"


def is_busy(code: int | None, reason: str | None) -> bool:
    """Whether the close says "not now", so that dialing at once is refused too."""
    return code == TRY_LATER or (code == POLICY and reason == "")


def redial_pause(code: int | None, reason: str | None, busy_in_a_row: int) -> float:
    """
    Least number of seconds between this close and the next dial.

    Args:
        busy_in_a_row: How many busy answers came in a row, this one included;
            1 for the first.
    """
    if not is_busy(code, reason):
        return 0.0
    if code == POLICY:
        pauses = CONNECTION_LIMIT_PAUSES
    else:
        # "Too many concurrent sessions ...; retry in 30 s or later"
        asked = _RETRY_IN.search(reason or "")
        if asked:
            return min(float(asked.group(1)), MAX_REQUESTED_PAUSE)
        pauses = BUSY_PAUSES
    return pauses[min(max(busy_in_a_row, 1), len(pauses)) - 1]
