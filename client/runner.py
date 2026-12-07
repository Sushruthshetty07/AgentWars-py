"""Async WebSocket match runner for AgentWars."""

from __future__ import annotations

import asyncio
import inspect
import json
import signal
from collections.abc import Callable
from typing import Any

import websockets
from websockets.exceptions import ConnectionClosed

from .board import BoardState, to_coord
from .types import (
    Action,
    AgentConfig,
    EndInfo,
    PlacedBomb,
    StartInfo,
    TurnState,
    move,
)
from .viewer import LocalViewer

SetupMatchFn = Callable[[StartInfo, dict[str, Any]], Any]
OnTurnFn = Callable[[TurnState, Any, dict[str, Any]], Action]
OnMatchEndFn = Callable[[EndInfo, Any, dict[str, Any]], Any]


async def _maybe_await(result: Any) -> Any:
    if inspect.isawaitable(result):
        return await result
    return result


def _parse_start(msg: dict[str, Any]) -> StartInfo:
    return StartInfo(
        match_id=str(msg["matchId"]),
        resume_token=str(msg["resumeToken"]),
        you=msg["you"],
        size=int(msg.get("size", 9)),
        pos=to_coord(msg["pos"]),
        opp_start=to_coord(msg["oppStart"]),
        obstacles=[to_coord(c) for c in msg.get("obstacles", [])],
        turn_timeout_ms=int(msg.get("turnTimeoutMs", 5000)),
        max_strikes=int(msg.get("maxStrikes", 3)),
        raw=msg,
    )


def _parse_turn(msg: dict[str, Any], board: BoardState) -> TurnState:
    pos = to_coord(msg["pos"])
    opp = to_coord(msg["opp"]) if msg.get("opp") is not None else None
    trails = [to_coord(c) for c in msg.get("trails", [])]
    pickup = bool(msg.get("pickup", False))
    has_bomb = bool(msg.get("hasBomb", False))
    placed_raw = msg.get("placed")
    placed = (
        PlacedBomb(
            pos=to_coord(placed_raw["pos"]),
            pt=int(placed_raw["pt"]),
            cd=int(placed_raw["cd"]) if placed_raw.get("cd") is not None else None,
        )
        if placed_raw is not None
        else None
    )
    strikes = int(msg.get("strikes", 0))
    t = int(msg["t"])
    deadline_ms = int(msg.get("deadlineMs", 0))

    board.update_from_turn(
        t=t,
        pos=pos,
        opp=opp,
        trails=trails,
        pickup=pickup,
        has_bomb=has_bomb,
        placed=placed,
        strikes=strikes,
    )

    return TurnState(
        t=t,
        pos=pos,
        opp=opp,
        trails=trails,
        pickup=pickup,
        has_bomb=has_bomb,
        placed=placed,
        strikes=strikes,
        deadline_ms=deadline_ms,
        board=board,
        raw=msg,
    )


async def _run_loop(
    *,
    config: AgentConfig,
    tournament_state: dict[str, Any],
    setup_match: SetupMatchFn,
    on_turn: OnTurnFn,
    on_match_end: OnMatchEndFn,
) -> None:
    if config.mode == "tournament" and not config.team_token:
        raise ValueError("TEAM_TOKEN is required when MODE=tournament")

    viewer = LocalViewer(port=config.viewer_port)
    bound_port = viewer.start()
    if bound_port is not None:
        print(f"[viewer] Listening at http://127.0.0.1:{bound_port}/")
    else:
        print("[viewer] Disabled (VIEWER_PORT=0 or no available port)")
    viewer.set_mode(config.mode)

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _request_stop() -> None:
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_stop)
        except NotImplementedError:
            pass

    active_start: StartInfo | None = None
    active_board: BoardState | None = None
    active_match_state: Any = None
    retried_turn: int | None = None
    backoff = 0.5
    session_done = False
    fatal_error = False

    try:
        while not stop_event.is_set() and not session_done:
            try:
                async with websockets.connect(
                    config.server_url,
                    ping_interval=15,
                    ping_timeout=15,
                    close_timeout=5,
                ) as ws:
                    backoff = 0.5
                    if active_start is not None:
                        resume_payload = {
                            "op": "resume",
                            "matchId": active_start.match_id,
                            "resumeToken": active_start.resume_token,
                        }
                        await ws.send(json.dumps(resume_payload))
                        viewer.log_event(f"Sent resume for {active_start.match_id[:8]}")
                    else:
                        token = config.team_token.strip()
                        await ws.send(
                            json.dumps({"op": "lobby_join", "token": token})
                        )
                        viewer.log_event("Joined lobby")

                    while not stop_event.is_set():
                        recv_task = asyncio.create_task(ws.recv())
                        stop_task = asyncio.create_task(stop_event.wait())
                        done, pending = await asyncio.wait(
                            {recv_task, stop_task},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for task in pending:
                            task.cancel()

                        if stop_task in done:
                            await ws.close()
                            break

                        raw_msg = recv_task.result()
                        if isinstance(raw_msg, bytes):
                            raw_msg = raw_msg.decode("utf-8")
                        msg = json.loads(raw_msg)
                        op = msg.get("op")

                        if op == "waiting":
                            viewer.log_event(
                                f"Waiting for opponent (match {str(msg.get('matchId', ''))[:8]}, seat {msg.get('you')})"
                            )

                        elif op == "start":
                            active_start = _parse_start(msg)
                            active_board = BoardState.from_start(
                                size=active_start.size,
                                you=active_start.you,
                                pos=active_start.pos,
                                opp_start=active_start.opp_start,
                                obstacles=active_start.obstacles,
                            )
                            retried_turn = None
                            active_match_state = await _maybe_await(
                                setup_match(active_start, tournament_state)
                            )
                            viewer.on_match_start(active_start, active_board, config.mode)
                            print(
                                f"[match] Start {active_start.match_id[:8]} | seat={active_start.you} "
                                f"pos={active_start.pos} oppStart={active_start.opp_start}"
                            )

                        elif op == "turn":
                            if active_board is None:
                                continue
                            state = _parse_turn(msg, active_board)
                            action = await _maybe_await(
                                on_turn(state, active_match_state, tournament_state)
                            )
                            if not isinstance(action, Action):
                                raise TypeError(
                                    f"on_turn must return an Action (use move(...) or place_bomb(...)), got {type(action).__name__}"
                                )
                            action_label = f"MOVE {action.dir}" if action.kind == "MOVE" else f"BOMB cd={action.cd}"
                            viewer.on_turn(state, action_label)
                            await ws.send(json.dumps(action.to_wire(state.t)))

                        elif op == "err":
                            err_t = msg.get("t")
                            code = msg.get("code", "ERR")
                            detail = msg.get("msg", "")
                            viewer.log_event(f"Server err (t={err_t}): {code} {detail}")
                            print(f"[err] t={err_t} {code}: {detail}")
                            if code in {
                                "INVALID_TEAM_TOKEN",
                                "TEAM_INACTIVE",
                                "SLOT_NOT_NOMINATED",
                                "PRACTICE_DISABLED",
                                "PRACTICE_BUDGET_EXCEEDED",
                            }:
                                print(f"[client] Fatal server error ({code}), exiting.")
                                fatal_error = True
                                session_done = True
                                break
                            if code in {
                                "RATE_LIMITED",
                                "PRACTICE_COOLDOWN",
                                "SERVER_OVERLOADED",
                            }:
                                retry_after_ms = msg.get("retryAfterMs")
                                wait_s = max(0.25, (int(retry_after_ms) if retry_after_ms is not None else 2000) / 1000.0)
                                backoff = wait_s
                                if active_start is None:
                                    await asyncio.sleep(wait_s)
                                    await ws.send(
                                        json.dumps({"op": "lobby_join", "token": config.team_token.strip()})
                                    )
                                continue
                            if code in {"ALREADY_ACTED", "ACTION_ALREADY_SUBMITTED", "WRONG_TURN"}:
                                continue
                            if (
                                active_board is not None
                                and err_t is not None
                                and int(err_t) == active_board.turn
                                and retried_turn != active_board.turn
                            ):
                                legal = active_board.legal_moves()
                                if legal:
                                    retried_turn = active_board.turn
                                    fallback = move(legal[0])
                                    await ws.send(
                                        json.dumps(fallback.to_wire(active_board.turn))
                                    )
                                    viewer.log_event(
                                        f"Fallback move {legal[0]} sent for t={active_board.turn}"
                                    )

                        elif op == "paused":
                            seat = msg.get("seat")
                            grace = msg.get("graceMs")
                            viewer.log_event(f"Match paused (seat {seat}, grace {grace}ms)")

                        elif op == "resumed":
                            seat = msg.get("seat")
                            viewer.log_event(f"Match resumed (seat {seat})")

                        elif op == "end":
                            end_info = EndInfo(
                                winner=msg.get("winner"),
                                reason=str(msg.get("reason", "")),
                                t=int(msg.get("t", 0)),
                                you=active_start.you if active_start else None,
                                final_board=msg.get("finalBoard"),
                                raw=msg,
                            )
                            viewer.on_match_end(
                                end_info.winner,
                                end_info.reason,
                                end_info.t,
                                you=end_info.you,
                                final_board=end_info.final_board,
                            )
                            print(
                                f"[match] End winner={end_info.winner} reason={end_info.reason} t={end_info.t}"
                            )
                            await _maybe_await(
                                on_match_end(end_info, active_match_state, tournament_state)
                            )
                            active_start = None
                            active_board = None
                            active_match_state = None
                            retried_turn = None

                        elif op == "lobby_waiting":
                            played = msg.get("played", 0)
                            total = msg.get("totalOpponents", 0)
                            queued = msg.get("queued", 0)
                            status = msg.get("status", "")
                            viewer.log_event(
                                f"Lobby waiting ({status}): played {played}/{total}, queued {queued}"
                            )
                            print(
                                f"[lobby] status={status} played={played}/{total} queued={queued}"
                            )

                        elif op == "lobby_quarantined":
                            reason = msg.get("reason", "")
                            detail = msg.get("msg", "")
                            viewer.log_event(f"Quarantined ({reason}): {detail}")
                            print(f"[lobby] Quarantined ({reason}): {detail}")
                            active_start = None
                            active_board = None
                            active_match_state = None
                            if config.mode == "tournament":
                                await asyncio.sleep(1.0)
                                await ws.send(
                                    json.dumps(
                                        {"op": "lobby_join", "token": config.team_token}
                                    )
                                )

                        elif op == "lobby_done":
                            played = msg.get("played", 0)
                            wins = msg.get("wins", 0)
                            draws = msg.get("draws", 0)
                            losses = msg.get("losses", 0)
                            points = msg.get("points", 0)
                            summary = (
                                f"Tournament done: played={played} W={wins} D={draws} L={losses} pts={points}"
                            )
                            viewer.log_event(summary, "lobby_done")
                            print(f"[lobby] {summary}")
                            session_done = True
                            break

                        elif op == "pong":
                            pass

            except (ConnectionClosed, OSError, asyncio.TimeoutError) as exc:
                if stop_event.is_set() or session_done:
                    break
                viewer.log_event(f"Disconnected ({exc}); reconnecting in {backoff:.1f}s")
                print(f"[ws] Disconnected ({exc}); reconnecting in {backoff:.1f}s...")
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(backoff * 2.0, 5.0)
    finally:
        if session_done and not fatal_error and bound_port is not None and not stop_event.is_set():
            print(f"[viewer] View match replay at http://127.0.0.1:{bound_port}/ (press Ctrl+C to exit)")
            try:
                await stop_event.wait()
            except asyncio.CancelledError:
                pass
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.remove_signal_handler(sig)
            except (NotImplementedError, ValueError):
                pass
        viewer.stop()


def run_agent(
    setup_match: SetupMatchFn,
    on_turn: OnTurnFn,
    on_match_end: OnMatchEndFn,
    tournament_state: dict[str, Any] | None = None,
    config: AgentConfig | None = None,
) -> None:
    """Run the AgentWars client until the practice match or tournament completes."""
    resolved_config = config if config is not None else AgentConfig.from_env()
    if not resolved_config.team_token.strip():
        raise ValueError("TEAM_TOKEN is required")
    resolved_state = tournament_state if tournament_state is not None else {}
    try:
        asyncio.run(
            _run_loop(
                config=resolved_config,
                tournament_state=resolved_state,
                setup_match=setup_match,
                on_turn=on_turn,
                on_match_end=on_match_end,
            )
        )
    except KeyboardInterrupt:
        pass
