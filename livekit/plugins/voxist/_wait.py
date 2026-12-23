"""A time limit that never loses a cancellation."""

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
    asyncio.wait_for as it is since Python 3.12.

    Before, it drops a cancellation that arrives as the awaitable completes:
    the task that was told to stop goes on, and whoever waits for its end,
    like a stream's aclose(), can wait for good.

    Raises:
        asyncio.TimeoutError: the time ran out; the awaitable was cancelled.
    """
    async with _limit(timeout):
        return await awaitable
