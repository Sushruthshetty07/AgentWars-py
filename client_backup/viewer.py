"""Local offline HTTP + SSE match viewer for AgentWars."""

from __future__ import annotations

import json
import queue
import threading
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .board import BoardState
from .types import StartInfo, TurnState

_VIEWER_HTML_PATH = Path(__file__).with_name("viewer.html")
_MAX_PORT_ATTEMPTS = 50
_MAX_EVENTS = 200


class LocalViewer:
    """Serves `viewer.html`, `/state`, and `/events` SSE on localhost."""

    def __init__(self, port: int = 3000) -> None:
        self.requested_port = port
        self.port: int | None = None
        self._lock = threading.Lock()
        self._subscribers: list[queue.Queue[str | None]] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._html_bytes = _VIEWER_HTML_PATH.read_bytes()

        self._state: dict[str, Any] = {
            "status": "IDLE",
            "mode": "",
            "matchId": "",
            "you": "",
            "size": 9,
            "maxStrikes": 3,
            "turnTimeoutMs": 5000,
            "obstacles": [],
            "result": "-",
            "history": [],
            "events": [],
        }

    @property
    def url(self) -> str | None:
        if self.port is None:
            return None
        return f"http://127.0.0.1:{self.port}/"

    def start(self) -> int | None:
        """Start the viewer server, returning the bound port or `None` if disabled."""
        if self.requested_port <= 0:
            return None

        viewer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    body = viewer._html_bytes
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if path == "/state":
                    body = viewer.snapshot_json().encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if path == "/events":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()

                    q: queue.Queue[str | None] = queue.Queue(maxsize=64)
                    with viewer._lock:
                        viewer._subscribers.append(q)
                        initial = viewer._snapshot_json_locked()

                    try:
                        self._write_sse("state", initial)
                        while True:
                            try:
                                payload = q.get(timeout=15.0)
                            except queue.Empty:
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                                continue
                            if payload is None:
                                break
                            self._write_sse("state", payload)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    finally:
                        with viewer._lock:
                            if q in viewer._subscribers:
                                viewer._subscribers.remove(q)
                    return

                self.send_response(HTTPStatus.NOT_FOUND)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def _write_sse(self, event: str, data: str) -> None:
                msg = f"event: {event}\ndata: {data}\n\n".encode("utf-8")
                self.wfile.write(msg)
                self.wfile.flush()

        for offset in range(_MAX_PORT_ATTEMPTS):
            candidate = self.requested_port + offset
            try:
                server = ThreadingHTTPServer(("127.0.0.1", candidate), Handler)
                server.daemon_threads = True
                self._server = server
                self.port = candidate
                self._thread = threading.Thread(
                    target=server.serve_forever,
                    name="agentwars-viewer",
                    daemon=True,
                )
                self._thread.start()
                return candidate
            except OSError:
                continue

        return None

    def stop(self) -> None:
        """Stop the viewer server and close active SSE streams."""
        with self._lock:
            for q in self._subscribers:
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass
            self._subscribers.clear()

        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except OSError:
                pass
            self._server = None
        self.port = None

    def snapshot_json(self) -> str:
        with self._lock:
            return self._snapshot_json_locked()

    def _snapshot_json_locked(self) -> str:
        return json.dumps(self._state)

    def _broadcast_locked(self) -> None:
        payload = self._snapshot_json_locked()
        for q in list(self._subscribers):
            try:
                q.put_nowait(payload)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(payload)
                except (queue.Empty, queue.Full):
                    pass

    def log_event(self, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            events: list[dict[str, str]] = self._state["events"]
            events.append({"time": ts, "msg": message})
            if len(events) > _MAX_EVENTS:
                del events[: len(events) - _MAX_EVENTS]
            self._broadcast_locked()

    def set_mode(self, mode: str) -> None:
        with self._lock:
            self._state["mode"] = mode
            self._broadcast_locked()

    def on_match_start(self, start: StartInfo, board: BoardState, mode: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        initial_snap = {
            "t": 0,
            "pos": list(start.pos),
            "opp": None,
            "oppLastSeen": list(start.opp_start),
            "trails": [],
            "pickup": False,
            "hasBomb": False,
            "placed": None,
            "strikes": 0,
        }
        with self._lock:
            self._state["status"] = "RUNNING"
            self._state["mode"] = mode
            self._state["matchId"] = start.match_id
            self._state["you"] = start.you
            self._state["size"] = start.size
            self._state["maxStrikes"] = start.max_strikes
            self._state["turnTimeoutMs"] = start.turn_timeout_ms
            self._state["obstacles"] = [list(c) for c in start.obstacles]
            self._state["result"] = "-"
            self._state["finalBoard"] = None
            self._state["history"] = [initial_snap]
            self._state["events"].append(
                {
                    "time": ts,
                    "msg": f"Match {start.match_id[:8]} started as {start.you} at {list(start.pos)}",
                }
            )
            self._broadcast_locked()

    def on_turn(self, state: TurnState) -> None:
        board = state.board
        snap = {
            "t": state.t,
            "pos": list(state.pos),
            "opp": list(state.opp) if state.opp is not None else None,
            "oppLastSeen": list(board.opp_last_seen) if board.opp_last_seen is not None else None,
            "trails": [list(c) for c in sorted(board.trails)],
            "pickup": state.pickup,
            "hasBomb": state.has_bomb,
            "placed": (
                {
                    "pos": list(state.placed.pos),
                    "pt": state.placed.pt,
                    "cd": state.placed.cd,
                }
                if state.placed is not None
                else None
            ),
            "strikes": state.strikes,
        }
        with self._lock:
            self._state["history"].append(snap)
            self._broadcast_locked()

    def on_match_end(
        self,
        winner: str | None,
        reason: str,
        turn: int,
        final_board: dict[str, Any] | None = None,
    ) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        summary = f"{'DRAW' if winner is None else f'Winner {winner}'} ({reason}) at T={turn}"
        with self._lock:
            self._state["status"] = "ENDED"
            self._state["result"] = summary
            self._state["finalBoard"] = final_board
            self._state["events"].append({"time": ts, "msg": summary})
            self._broadcast_locked()
