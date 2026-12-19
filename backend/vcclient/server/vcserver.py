from __future__ import annotations

import asyncio
import errno
import os
import socket
import sys
import threading
from typing import TYPE_CHECKING, Any

import portpicker
import uvicorn

from vcclient.logger import logger
from vcclient.server.vcserver_rest_api import get_rest_api

if TYPE_CHECKING:
    from fastapi import FastAPI

    from vcclient.server.vcserver_websocket import WebSocketHub


def _bind_server_sockets(host: str, port: int) -> list[socket.socket]:
    """Pre-bind TCP listening sockets with platform-appropriate conflict detection.

    Pre-binding before `uvicorn.Server.serve(sockets=...)` ensures overlapping `127.0.0.1:<port>`
    (desktop host) and `0.0.0.0:<port>` (standalone/dev backend) listeners fail consistently on
    startup, recording `OSError` on `VCServer.startup_error` instead of coexisting silently or
    exiting the server thread via `sys.exit`:
    - Windows (`os.name == "nt"`): sets `SO_EXCLUSIVEADDRUSE` so WinSock2 rejects wildcard/loopback
      overlap on the same port.
    - Linux (`sys.platform.startswith("linux")`): sets `SO_REUSEADDR` to allow immediate rebinding
      over `TIME_WAIT` sockets while the Linux kernel still rejects active `LISTEN` overlap.
    - macOS and other POSIX systems: leaves `SO_REUSEADDR` unset (`0`) so BSD/XNU wildcard conflict
      checks reject simultaneous `127.0.0.1:<port>` and `0.0.0.0:<port>` listeners.
    """
    target_host: str | None = None if host == "" else host
    infos = socket.getaddrinfo(
        target_host,
        port,
        family=socket.AF_UNSPEC,
        type=socket.SOCK_STREAM,
        flags=socket.AI_PASSIVE,
    )
    unique_infos: list[tuple[Any, Any, int, Any]] = []
    seen: set[tuple[Any, Any]] = set()
    for af, socktype, proto, _canonname, sa in infos:
        key = (af, sa)
        if key not in seen:
            seen.add(key)
            unique_infos.append((af, socktype, proto, sa))

    sockets: list[socket.socket] = []
    resolved_port = port
    completed = False
    try:
        for af, socktype, proto, sa in unique_infos:
            try:
                sock = socket.socket(af, socktype, proto)
            except OSError:
                continue
            try:
                if os.name == "nt":
                    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                elif sys.platform.startswith("linux"):
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                if af == socket.AF_INET6 and hasattr(socket, "IPPROTO_IPV6"):
                    sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                bind_addr = (sa[0], resolved_port, *sa[2:]) if (port == 0 and resolved_port != 0) else sa
                sock.bind(bind_addr)
                if resolved_port == 0:
                    resolved_port = int(sock.getsockname()[1])
                sock.setblocking(False)
                sockets.append(sock)
            except OSError as err:
                sock.close()
                if err.errno == errno.EADDRNOTAVAIL:
                    continue
                raise
        if not sockets:
            raise OSError(f"Could not bind on any address for {host!r}:{port}")
        completed = True
        return sockets
    finally:
        if not completed:
            for s in sockets:
                s.close()


class VCServer:
    port: int = 0
    server_thread: threading.Thread | None = None
    server: uvicorn.Server
    loop: asyncio.AbstractEventLoop
    app: FastAPI
    ws_hub: WebSocketHub
    startup_error: OSError | None = None

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int | None = None,
    ):
        super().__init__()
        self.host = host
        self.port = port if port is not None else portpicker.pick_unused_port()
        self.app = get_rest_api()
        self.ws_hub = self.app.state.ws_hub
        self.startup_error = None

    def start(self):
        self.startup_error = None
        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="info",
            log_config=None,
            timeout_graceful_shutdown=5,
        )

        self.server = uvicorn.Server(config)
        self.server_thread = threading.Thread(target=self.start_server)
        self.server_thread.start()
        return self.port

    async def stop_all_sockets(self) -> None:
        await self.ws_hub.close_all()

    def start_server(self):
        logger.info("Starting VCServer on port %s", self.port)
        if os.name == "nt":
            self.loop = asyncio.SelectorEventLoop()
        else:
            self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        bound_sockets: list[socket.socket] | None = None
        try:
            if isinstance(self.server, uvicorn.Server):
                cfg_host = self.server.config.host
                cfg_port = self.server.config.port
                try:
                    bound_sockets = _bind_server_sockets(cfg_host, cfg_port)
                except OSError as exc:
                    self.startup_error = exc
                    logger.error("Failed to bind %s:%s: %s", cfg_host, cfg_port, exc)
                    return
                self.loop.run_until_complete(self.server.serve(sockets=bound_sockets))
            else:
                self.loop.run_until_complete(self.server.serve())
        finally:
            if bound_sockets is not None:
                for sock in bound_sockets:
                    try:
                        sock.close()
                    except Exception:
                        pass
            try:
                self.loop.run_until_complete(self.stop_all_sockets())
            except Exception:
                pass

            pending = [t for t in asyncio.all_tasks(self.loop) if not t.done()]
            for task in pending:
                task.cancel()
            if pending:
                self.loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))

            try:
                self.loop.run_until_complete(self.loop.shutdown_asyncgens())
            except Exception:
                pass
            self.loop.close()

    def stop(self):
        logger.info("wait vcserver to stop...")
        if hasattr(self, "loop") and self.loop and self.loop.is_running():
            future = asyncio.run_coroutine_threadsafe(self.ws_hub.close_all(), self.loop)
            try:
                future.result(timeout=2)
            except Exception:
                pass
        if hasattr(self, "server") and self.server:
            self.server.should_exit = True
        if hasattr(self, "server_thread") and self.server_thread and self.server_thread.is_alive():
            self.server_thread.join(timeout=10)
            if self.server_thread.is_alive():
                logger.error("Server thread failed to terminate within timeout")
                return False
        logger.info("wait vcserver to stop...done")
        return True
