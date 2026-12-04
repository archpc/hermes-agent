"""Event-driven ``uvicorn.Server`` subclass and per-response HTTP ``Date`` ASGI wrapper.

Eliminates Uvicorn's 10 Hz ``await asyncio.sleep(0.1)`` idle polling in ``Server.main_loop()``
without forking ``uvicorn``, while preserving signal/programmatic shutdown and RFC ``Date`` headers.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from email.utils import formatdate

import uvicorn


def wrap_asgi_with_date_header(app):
    """Inject an RFC-7231 ``Date`` header on HTTP responses without a background timer."""
    cached_sec = -1
    cached_value = b""

    def _current_date_bytes() -> bytes:
        nonlocal cached_sec, cached_value
        now_sec = int(time.time())
        if now_sec != cached_sec:
            cached_sec = now_sec
            cached_value = formatdate(now_sec, usegmt=True).encode("latin-1")
        return cached_value

    async def _wrapped(scope, receive, send):
        if scope.get("type") != "http":
            await app(scope, receive, send)
            return

        async def _send_with_date(message):
            if message.get("type") == "http.response.start":
                headers = list(message.get("headers") or ())
                if not any(name.lower() == b"date" for name, _ in headers):
                    headers.insert(0, (b"date", _current_date_bytes()))
                    message = {**message, "headers": headers}
            await send(message)

        await app(scope, receive, _send_with_date)

    return _wrapped


class EventDrivenUvicornServer(uvicorn.Server):
    """``uvicorn.Server`` that awaits an ``asyncio.Event`` instead of polling at 10 Hz."""

    def __init__(self, config: uvicorn.Config) -> None:
        self._should_exit_flag = False
        self._exit_event: asyncio.Event | None = None
        self._exit_loop: asyncio.AbstractEventLoop | None = None
        super().__init__(config)

    @property
    def should_exit(self) -> bool:
        return self._should_exit_flag

    @should_exit.setter
    def should_exit(self, value: bool) -> None:
        self._should_exit_flag = bool(value)
        if self._should_exit_flag:
            self._signal_exit_event()

    def _signal_exit_event(self) -> None:
        event, loop = self._exit_event, self._exit_loop
        if event is not None and loop is not None and not loop.is_closed():
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(event.set)

    async def main_loop(self) -> None:
        if self.limit_max_requests is not None or self.config.callback_notify is not None:
            await super().main_loop()
            return
        self._exit_loop = asyncio.get_running_loop()
        self._exit_event = asyncio.Event()
        if self.should_exit:
            self._exit_event.set()
        try:
            await self._exit_event.wait()
        finally:
            self._exit_event = None
            self._exit_loop = None
