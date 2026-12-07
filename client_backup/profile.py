"""In-process agent-only computational cost profiler for AgentWars Python agents.

Measures ONLY `setup_match`, `on_turn`, and `on_match_end` using Python's
`time.process_time_ns()`, `time.perf_counter_ns()`, and `tracemalloc` — completely
excluding WebSocket/SDK overhead and background OS tasks.

Usage:
    python3 -m client.profile [--matches 5] [--server ws://localhost:8080/ws/agent]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import play  # noqa: E402
from client import AgentConfig, run_agent  # noqa: E402


def _stats(values: list[float]) -> tuple[float, float, float, float, float]:
    if not values:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    s = sorted(values)
    n = len(s)
    mid = n // 2
    median = (s[mid - 1] + s[mid]) / 2.0 if n % 2 == 0 else s[mid]
    p95 = s[min(n - 1, int(n * 0.95))]
    return (s[0], median, sum(s) / n, p95, s[-1])


def _print_table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt_row = lambda r: "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(r)) + " |"
    print(sep)
    print(fmt_row(headers))
    print(sep)
    for row in rows:
        print(fmt_row(row))
    print(sep)


def _run_one(match_idx: int, config: AgentConfig) -> dict[str, Any]:
    turn_cpu_ms: list[float] = []
    turn_wall_ms: list[float] = []
    setup_cpu_ms = 0.0
    end_cpu_ms = 0.0
    peak_mem_kb = 0.0
    outcome: dict[str, Any] = {"winner": "-", "reason": "-", "turns": 0}

    tracemalloc.start()

    def wrapped_setup(start: Any, t_state: dict[str, Any]) -> Any:
        nonlocal setup_cpu_ms, peak_mem_kb
        tracemalloc.reset_peak()
        c0 = time.process_time_ns()
        res = play.setup_match(start, t_state)
        setup_cpu_ms += (time.process_time_ns() - c0) / 1_000_000.0
        _, peak = tracemalloc.get_traced_memory()
        peak_mem_kb = max(peak_mem_kb, peak / 1024.0)
        return res

    def wrapped_turn(state: Any, m_state: Any, t_state: dict[str, Any]) -> Any:
        nonlocal peak_mem_kb
        c0 = time.process_time_ns()
        w0 = time.perf_counter_ns()
        act = play.on_turn(state, m_state, t_state)
        turn_wall_ms.append((time.perf_counter_ns() - w0) / 1_000_000.0)
        turn_cpu_ms.append((time.process_time_ns() - c0) / 1_000_000.0)
        _, peak = tracemalloc.get_traced_memory()
        peak_mem_kb = max(peak_mem_kb, peak / 1024.0)
        return act

    def wrapped_end(end: Any, m_state: Any, t_state: dict[str, Any]) -> None:
        nonlocal end_cpu_ms, peak_mem_kb
        c0 = time.process_time_ns()
        play.on_match_end(end, m_state, t_state)
        end_cpu_ms += (time.process_time_ns() - c0) / 1_000_000.0
        _, peak = tracemalloc.get_traced_memory()
        peak_mem_kb = max(peak_mem_kb, peak / 1024.0)
        outcome["winner"] = end.winner or "DRAW"
        outcome["reason"] = end.reason
        outcome["turns"] = end.t

    try:
        run_agent(
            wrapped_setup,
            wrapped_turn,
            wrapped_end,
            play.tournament_state,
            config,
        )
    finally:
        tracemalloc.stop()

    return {
        "match": match_idx,
        "winner": outcome["winner"],
        "reason": outcome["reason"],
        "turns": outcome["turns"],
        "total_cpu_ms": setup_cpu_ms + end_cpu_ms + sum(turn_cpu_ms),
        "total_wall_ms": sum(turn_wall_ms),
        "turn_cpu_ms": turn_cpu_ms,
        "turn_wall_ms": turn_wall_ms,
        "peak_mem_kb": peak_mem_kb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile AgentWars Python agent functions only.")
    parser.add_argument("--server", default=os.getenv("SERVER_URL", "ws://localhost:8080/ws/agent"))
    parser.add_argument("--matches", type=int, default=5)
    args = parser.parse_args()

    config = AgentConfig(
        server_url=args.server,
        mode="practice",
        team_name="ProfiledPyAgent",
        team_token="",
        viewer_port=0,
    )

    print("\nAgentWars Agent-Only Computational Cost Report (Python SDK)")
    print(f"Server  : {args.server}")
    print(f"Matches : {args.matches} | Scope: setup_match + on_turn + on_match_end ONLY\n")

    results = [_run_one(i + 1, config) for i in range(max(1, args.matches))]

    print("=== Per-Match Agent-Only Breakdown ===")
    _print_table(
        ["Match", "Winner", "Reason", "Turns", "Total CPU (ms)", "Total Wall (ms)", "Avg Turn CPU (ms)", "Peak Turn CPU (ms)", "Peak Traced Mem (KB)"],
        [
            [
                str(r["match"]),
                str(r["winner"]),
                str(r["reason"]),
                str(r["turns"]),
                f"{r['total_cpu_ms']:.3f}",
                f"{r['total_wall_ms']:.3f}",
                f"{_stats(r['turn_cpu_ms'])[2]:.3f}",
                f"{_stats(r['turn_cpu_ms'])[4]:.3f}",
                f"{r['peak_mem_kb']:.1f}",
            ]
            for r in results
        ],
    )

    all_turn_cpu = _stats([x for r in results for x in r["turn_cpu_ms"]])
    all_turn_wall = _stats([x for r in results for x in r["turn_wall_ms"]])
    match_cpu = _stats([r["total_cpu_ms"] for r in results])
    peak_mem = _stats([r["peak_mem_kb"] for r in results])
    turns = _stats([float(r["turns"]) for r in results])

    def row(label: str, st: tuple[float, float, float, float, float], dec: int = 3) -> list[str]:
        return [label, f"{st[0]:.{dec}f}", f"{st[1]:.{dec}f}", f"{st[2]:.{dec}f}", f"{st[3]:.{dec}f}", f"{st[4]:.{dec}f}"]

    print("\n=== Agent-Only Aggregate Summary ===")
    _print_table(
        ["Metric", "Low", "Median", "Avg", "p95", "High"],
        [
            row("Per-Turn CPU Time (ms)", all_turn_cpu, 3),
            row("Per-Turn Wall Time (ms)", all_turn_wall, 3),
            row("Total Agent CPU per match (ms)", match_cpu, 3),
            row("Agent Peak Traced Mem (KB)", peak_mem, 1),
            row("Turns per match", turns, 0),
        ],
    )


if __name__ == "__main__":
    main()
