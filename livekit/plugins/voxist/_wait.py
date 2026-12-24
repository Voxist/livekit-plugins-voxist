"""A time limit that does not lose a cancellation as the call completes."""

from __future__ import annotations

import sys
from collections.abc import Awaitable
from typing import TypeVar

if sys.version_info >= (3, 11):
    from asyncio import timeout as _limit
else:
    from async_timeout import timeout as _limit

T = TypeVar("T")


async def wait_for(awaitable: Awaitable[T], timeout: float | None) -> T:
    """
    What asyncio.wait_for does since Python 3.12.

    Before, that one drops a cancellation that arrives as the awaitable completes:
    the task that was told to stop goes on, and whoever waits for its end,
    like a stream's aclose(), can wait for good.

    On Python 3.10 a cancellation at the very moment the time runs out still
    shows as TimeoutError only.

    Raises:
        asyncio.TimeoutError: the time ran out; the awaitable was cancelled.
    """
    async with _limit(timeout):
        return await awaitable
