"""Lifecycle and HTTP Date header parity tests for EventDrivenUvicornServer."""

import asyncio
import email.utils
import signal
import threading
import time
import urllib.request

import uvicorn

from hermes_cli.web_server_uvicorn import (
    EventDrivenUvicornServer,
    wrap_asgi_with_date_header,
)


async def _hello_app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            msg = await receive()
            if msg["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            elif msg["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return
    await send({
        "type": "http.response.start",
        "status": 200,
        "headers": [(b"content-type", b"text/plain")],
    })
    await send({"type": "http.response.body", "body": b"ok"})


def test_event_driven_server_lifecycle_and_http_date_parity():
    app = wrap_asgi_with_date_header(_hello_app)
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", date_header=False)
    server = EventDrivenUvicornServer(config)

    ready = threading.Event()
    errors = []

    def _run():
        async def _serve():
            if not config.loaded:
                config.load()
            server.lifespan = config.lifespan_class(config)
            await server.startup()
            ready.set()
            await server.main_loop()
            if server.started:
                await server.shutdown()

        try:
            asyncio.run(_serve())
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    assert ready.wait(timeout=5.0)
    try:
        port = server.servers[0].sockets[0].getsockname()[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3.0) as resp:
            assert resp.status == 200
            assert resp.read() == b"ok"
            date_hdr = resp.headers.get("Date")
            assert date_hdr is not None
            parsed = email.utils.parsedate_to_datetime(date_hdr)
            assert abs(parsed.timestamp() - time.time()) < 5.0
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)

    assert not thread.is_alive()
    assert not errors


def test_event_driven_server_handle_exit_wakes_main_loop():
    app = wrap_asgi_with_date_header(_hello_app)
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", date_header=False)
    server = EventDrivenUvicornServer(config)

    async def _run():
        task = asyncio.create_task(server.main_loop())
        await asyncio.sleep(0.02)
        assert not task.done()
        server.handle_exit(signal.SIGTERM, None)
        await asyncio.wait_for(task, timeout=1.0)
        assert server.should_exit

    asyncio.run(_run())


def test_date_header_wrapper_preserves_explicit_date_and_skips_non_http():
    async def _custom_date_app(scope, receive, send):
        await send({
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"Date", b"Thu, 01 Jan 1970 00:00:00 GMT")],
        })

    async def _run():
        sent = []
        async def _collect(msg):
            sent.append(msg)
        wrapped = wrap_asgi_with_date_header(_custom_date_app)
        await wrapped({"type": "http"}, lambda: None, _collect)
        assert sent[0]["headers"] == [(b"Date", b"Thu, 01 Jan 1970 00:00:00 GMT")]

        ws_sent = []
        async def _ws_collect(msg):
            ws_sent.append(msg)
        async def _ws_app(scope, receive, send):
            await send({"type": "websocket.accept"})
        await wrap_asgi_with_date_header(_ws_app)({"type": "websocket"}, lambda: None, _ws_collect)
        assert ws_sent == [{"type": "websocket.accept"}]

    asyncio.run(_run())
