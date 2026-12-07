"""Benchmark harness for AgentWars Isolation Arena bots.

Usage:
    python bench.py <bot1> <bot2> [total_games=300]

Supports bot names:
    random, greedy, or any module name (e.g. play, play_v1, play_v2, play_v3).
Runs paired games across both seats (A and B) with a fixed seed per board pair.
"""

from __future__ import annotations

import importlib
import math
import random
import sys
import time
from collections import deque
from typing import Any

from client import StartInfo, TurnState, move
from client.board import BoardState
from client.types import DIR_DELTAS, PlacedBomb

N = 9
CENTRE = (4, 4)


def _nbrs(c: tuple[int, int]) -> list[tuple[int, int]]:
    return [
        (c[0] + dr, c[1] + dc)
        for dr, dc in DIR_DELTAS.values()
        if 0 <= c[0] + dr < N and 0 <= c[1] + dc < N
    ]


def _zone(p: tuple[int, int]) -> set[tuple[int, int]]:
    return {
        (p[0] + dr, p[1] + dc)
        for dr in (-1, 0, 1)
        for dc in (-1, 0, 1)
        if 0 <= p[0] + dr < N and 0 <= p[1] + dc < N
    }


class BotAdapter:
    def __init__(self, name: str, setup_fn: Any, turn_fn: Any):
        self.name = name
        self.setup_match = setup_fn
        self.on_turn = turn_fn


def make_random_bot(seed_base: int = 10000) -> BotAdapter:
    counter = [0]

    def setup(start: StartInfo, ts: dict[str, Any]) -> dict[str, Any]:
        counter[0] += 1
        return {"rng": random.Random(seed_base + counter[0])}

    def turn(state: TurnState, ms: dict[str, Any], ts: dict[str, Any]) -> Any:
        legal = state.board.legal_moves()
        if state.placed is not None:
            bp = state.placed.pos
            legal = [d for d in legal if state.board.simulate_move(d) != bp] or legal
        return move(ms["rng"].choice(legal)) if legal else move("N")

    return BotAdapter("random", setup, turn)


def make_greedy_bot(seed_base: int = 20000) -> BotAdapter:
    counter = [0]

    def setup(start: StartInfo, ts: dict[str, Any]) -> dict[str, Any]:
        counter[0] += 1
        return {"rng": random.Random(seed_base + counter[0])}

    def turn(state: TurnState, ms: dict[str, Any], ts: dict[str, Any]) -> Any:
        b = state.board
        legal = b.legal_moves()
        if state.placed is not None:
            bp = state.placed.pos
            legal = [d for d in legal if b.simulate_move(d) != bp] or legal
        if not legal:
            return move("N")
        blocked = set(b.obstacles) | set(b.trails) | {state.pos}
        if state.placed is not None:
            blocked.add(state.placed.pos)
        best = None
        for d in legal:
            c = b.simulate_move(d)
            seen = {c}
            dq = deque([c])
            while dq:
                x = dq.popleft()
                for nb in _nbrs(x):
                    if nb not in seen and nb not in blocked:
                        seen.add(nb)
                        dq.append(nb)
            v = len(seen) + ms["rng"].random() * 0.1
            if best is None or v > best[0]:
                best = (v, d)
        return move(best[1])

    return BotAdapter("greedy", setup, turn)


def make_minimax_bot(seed_base: int = 30000) -> BotAdapter:
    """Depth 3-4 simultaneous-move worst-case minimax bot with Voronoi territory eval."""
    size = N * N
    nbrs_idx = tuple(
        tuple(
            (r + dr) * N + (c + dc)
            for dr, dc in DIR_DELTAS.values()
            if 0 <= r + dr < N and 0 <= c + dc < N
        )
        for r in range(N)
        for c in range(N)
    )
    zone_set = tuple(
        frozenset(
            (r + dr) * N + (c + dc)
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if 0 <= r + dr < N and 0 <= c + dc < N
        )
        for r in range(N)
        for c in range(N)
    )
    vis_idx = tuple(
        tuple(
            (r + dr) * N + (c + dc)
            for dr in range(-2, 3)
            for dc in range(-2, 3)
            if 0 <= r + dr < N and 0 <= c + dc < N
        )
        for r in range(N)
        for c in range(N)
    )
    centre_idx = 4 * N + 4
    delta_to_dir = {v: k for k, v in DIR_DELTAS.items()}
    bfs_stamp = [0] * size
    stamp_ref = [0]

    def bfs_d(src: int, blocked: list[bool]) -> list[int]:
        stamp_ref[0] += 1
        sid = stamp_ref[0]
        dist = [-1] * size
        if blocked[src]:
            return dist
        bfs_stamp[src] = sid
        dist[src] = 0
        dq = deque((src,))
        while dq:
            c = dq.popleft()
            nd = dist[c] + 1
            for nb in nbrs_idx[c]:
                if not blocked[nb] and bfs_stamp[nb] != sid:
                    bfs_stamp[nb] = sid
                    dist[nb] = nd
                    dq.append(nb)
        return dist

    def eval_voronoi(me_i: int, opp_i: int, blocked: list[bool]) -> float:
        ex_m = sum(1 for nb in nbrs_idx[me_i] if not blocked[nb])
        if ex_m == 0:
            return -500.0
        ex_o = sum(1 for nb in nbrs_idx[opp_i] if not blocked[nb])
        dm = bfs_d(me_i, blocked)
        do = bfs_d(opp_i, blocked)
        mine = theirs = 0
        my_sp = 0
        for c in range(size):
            d_m = dm[c]
            d_o = do[c]
            if d_m >= 0:
                my_sp += 1
                if d_o < 0 or d_m < d_o:
                    mine += 1
                elif d_o < d_m:
                    theirs += 1
            elif d_o >= 0:
                theirs += 1
        if ex_o == 0:
            return 400.0 + my_sp
        return 0.6 * (mine - theirs) + 1.0 * my_sp + 0.35 * min(ex_m, 4)

    def minimax_search(
        cur_m: int,
        cur_o: int,
        depth: int,
        alpha: float,
        blocked: list[bool],
        deadline: float,
    ) -> float:
        if time.perf_counter() >= deadline:
            return eval_voronoi(cur_m, cur_o, blocked)
        m_moves = [nb for nb in nbrs_idx[cur_m] if not blocked[nb] and nb != cur_o]
        if not m_moves:
            return -500.0 - depth
        o_moves = [nb for nb in nbrs_idx[cur_o] if not blocked[nb] and nb != cur_m]
        if not o_moves:
            return 400.0 + depth
        if depth == 0:
            return eval_voronoi(cur_m, cur_o, blocked)

        # Quick move ordering when branching is wide
        if len(m_moves) > 4:
            m_moves = sorted(
                m_moves,
                key=lambda x: sum(1 for nb in nbrs_idx[x] if not blocked[nb]),
                reverse=True,
            )[:4]
        if len(o_moves) > 4:
            o_moves = sorted(
                o_moves,
                key=lambda x: max(abs(x // N - cur_m // N), abs(x % N - cur_m % N)),
            )[:4]

        best = -1e9
        cur_alpha = alpha
        for m_n in m_moves:
            worst = 1e9
            for o_n in o_moves:
                if o_n == m_n:
                    w = blocked[m_n]
                    blocked[m_n] = True
                    v = minimax_search(cur_m, cur_o, depth - 1, cur_alpha, blocked, deadline)
                    blocked[m_n] = w
                else:
                    w1, w2 = blocked[cur_m], blocked[cur_o]
                    blocked[cur_m] = True
                    blocked[cur_o] = True
                    v = minimax_search(m_n, o_n, depth - 1, cur_alpha, blocked, deadline)
                    blocked[cur_m], blocked[cur_o] = w1, w2
                if v < worst:
                    worst = v
                if worst <= cur_alpha:
                    break
            if worst > best:
                best = worst
            if best > cur_alpha:
                cur_alpha = best
        return best

    counter = [0]

    def setup(start: StartInfo, ts: dict[str, Any]) -> dict[str, Any]:
        counter[0] += 1
        return {
            "rng": random.Random(seed_base + counter[0]),
            "obs": {r * N + c for r, c in start.obstacles},
            "trails": set(),
            "prev_placed": None,
            "opp_last": start.opp_start[0] * N + start.opp_start[1],
        }

    def turn(state: TurnState, ms: dict[str, Any], ts: dict[str, Any]) -> Any:
        t0 = time.perf_counter()
        deadline = t0 + 0.12
        b = state.board
        me = state.pos[0] * N + state.pos[1]
        if ms["prev_placed"] is not None and state.placed is None:
            ms["trails"] -= zone_set[ms["prev_placed"]]
        ms["prev_placed"] = (state.placed.pos[0] * N + state.placed.pos[1]) if state.placed else None
        vis_tr = {r * N + c for r, c in state.trails}
        for vc in vis_idx[me]:
            if vc in vis_tr:
                ms["trails"].add(vc)
            else:
                ms["trails"].discard(vc)
        if state.opp is not None:
            ms["opp_last"] = state.opp[0] * N + state.opp[1]

        legal = b.legal_moves()
        if state.placed is not None:
            bp = state.placed.pos
            legal = [d for d in legal if b.simulate_move(d) != bp] or legal
        if not legal:
            return move("N")

        # Filter away from active bomb zone if possible
        if state.placed is not None:
            b_idx = state.placed.pos[0] * N + state.placed.pos[1]
            z = zone_set[b_idx]
            safe_d = [
                d for d in legal
                if (c := b.simulate_move(d)) is not None and (c[0] * N + c[1]) not in z
            ]
            if safe_d:
                legal = safe_d

        blocked = [False] * size
        for i in ms["obs"]:
            blocked[i] = True
        for i in ms["trails"]:
            blocked[i] = True
        if state.placed is not None:
            blocked[state.placed.pos[0] * N + state.placed.pos[1]] = True

        if state.opp is not None:
            opp = state.opp[0] * N + state.opp[1]
            o_moves = [nb for nb in nbrs_idx[opp] if not blocked[nb] and nb != me] or [opp]
            # Depth 3 normally (plus current move = 4 plies); depth 4 when branching is small
            cands = [(d, b.simulate_move(d)) for d in legal]
            cands = [(d, c[0] * N + c[1]) for d, c in cands if c is not None]
            rem_depth = 3 if (len(cands) <= 4 and len(o_moves) <= 4) else 2

            best_d = cands[0][0]
            alpha = -1e9
            for d, m_i in cands:
                worst = 1e9
                for o_i in o_moves:
                    if o_i == m_i:
                        w = blocked[m_i]
                        blocked[m_i] = True
                        v = minimax_search(me, opp, rem_depth, alpha, blocked, deadline)
                        blocked[m_i] = w
                    else:
                        w1, w2 = blocked[me], blocked[opp]
                        blocked[me] = True
                        blocked[opp] = True
                        v = minimax_search(m_i, o_i, rem_depth, alpha, blocked, deadline)
                        blocked[me], blocked[opp] = w1, w2
                    if v < worst:
                        worst = v
                    if worst <= alpha:
                        break
                val = worst + ms["rng"].random() * 1e-4
                if val > alpha:
                    alpha = val
                    best_d = d
            return move(best_d)

        # Hidden opp: 1-ply Voronoi vs opp_last / centre + pickup preference
        opp_est = ms["opp_last"] if ms["opp_last"] != me and not blocked[ms["opp_last"]] else centre_idx
        best_d = legal[0]
        best_v = -1e9
        blocked[me] = True
        for d in legal:
            c = b.simulate_move(d)
            if c is None:
                continue
            m_i = c[0] * N + c[1]
            v = eval_voronoi(m_i, opp_est, blocked) + ms["rng"].random() * 1e-4
            if state.pickup and m_i == centre_idx:
                v += 4.0
            if v > best_v:
                best_v = v
                best_d = d
        return move(best_d)

    return BotAdapter("minimax", setup, turn)


def load_bot(spec: str) -> BotAdapter:
    if spec == "random":
        return make_random_bot()
    if spec == "greedy":
        return make_greedy_bot()
    if spec == "minimax":
        return make_minimax_bot()
    mod = importlib.import_module(spec)
    return BotAdapter(spec, mod.setup_match, mod.on_turn)


class SimGame:
    def __init__(self, bots: dict[str, BotAdapter], rng: random.Random):
        self.rng = rng
        self.bots = bots
        self.pos: dict[str, tuple[int, int]] = {"A": (4, 3), "B": (4, 5)}
        k = rng.choice([1, 2, 3])
        obs: set[tuple[int, int]] = set()
        free = [
            (r, c)
            for r in range(N)
            for c in range(N)
            if (r, c) != CENTRE and (r, c) not in self.pos.values()
        ]
        while len(obs) < 2 * k:
            c = rng.choice(free)
            m = (8 - c[0], 8 - c[1])
            if c == m or c in self.pos.values() or m in self.pos.values():
                continue
            obs.add(c)
            obs.add(m)
        self.obstacles = obs
        self.trails: set[tuple[int, int]] = set()
        self.has_bomb = {"A": False, "B": False}
        self.appear = rng.randint(3, 12)
        self.pickup = False
        self.bomb_spawned = False
        self.destroyed = False
        self.placed: tuple[tuple[int, int], int, int, str] | None = None
        self.boards: dict[str, BoardState] = {}
        self.ms: dict[str, Any] = {}
        self.times_ms: dict[str, list[float]] = {"A": [], "B": []}
        self.invalid = {"A": 0, "B": 0}
        self.crashes = {"A": 0, "B": 0}
        self.self_kills = {"A": 0, "B": 0}
        for s in ("A", "B"):
            o = "B" if s == "A" else "A"
            si = StartInfo(
                match_id="bench",
                resume_token="x",
                you=s,
                size=N,
                pos=self.pos[s],
                opp_start=self.pos[o],
                obstacles=sorted(self.obstacles),
                turn_timeout_ms=3000,
                max_strikes=3,
            )
            self.boards[s] = BoardState.from_start(
                size=N,
                you=s,
                pos=self.pos[s],
                opp_start=self.pos[o],
                obstacles=sorted(self.obstacles),
            )
            self.ms[s] = bots[s].setup_match(si, {})

    def blocked_for_move(self) -> set[tuple[int, int]]:
        b = set(self.obstacles) | set(self.trails)
        if self.placed is not None:
            b.add(self.placed[0])
        return b

    def legal(self, s: str) -> list[tuple[int, int]]:
        o = "B" if s == "A" else "A"
        bl = self.blocked_for_move()
        return [nb for nb in _nbrs(self.pos[s]) if nb not in bl and nb != self.pos[o]]

    def state_for(self, s: str, t: int) -> TurnState:
        o = "B" if s == "A" else "A"
        me = self.pos[s]
        vis = lambda c: abs(c[0] - me[0]) <= 2 and abs(c[1] - me[1]) <= 2
        trails = [c for c in self.trails if vis(c)]
        opp = self.pos[o] if vis(self.pos[o]) else None
        placed = None
        if self.placed is not None:
            pp, pt, cd, owner = self.placed
            placed = PlacedBomb(pos=pp, pt=pt, cd=cd if owner == s else None)
        board = self.boards[s]
        board.update_from_turn(
            t=t,
            pos=me,
            opp=opp,
            trails=trails,
            pickup=self.pickup,
            has_bomb=self.has_bomb[s],
            placed=placed,
            strikes=0,
        )
        return TurnState(
            t=t,
            pos=me,
            opp=opp,
            trails=trails,
            pickup=self.pickup,
            has_bomb=self.has_bomb[s],
            placed=placed,
            strikes=0,
            deadline_ms=3000,
            board=board,
        )

    def play(self, max_turns: int = 200) -> tuple[str | None, str, int]:
        for t in range(1, max_turns):
            if (
                not self.pickup
                and not self.bomb_spawned
                and not self.destroyed
                and not self.has_bomb["A"]
                and not self.has_bomb["B"]
                and self.appear <= t <= 12
                and CENTRE not in self.pos.values()
            ):
                self.trails.discard(CENTRE)
                self.pickup = True
                self.bomb_spawned = True

            la, lb = self.legal("A"), self.legal("B")
            if not la and not lb:
                return None, "both stuck", t
            if not la:
                return "B", "A stuck", t
            if not lb:
                return "A", "B stuck", t

            acts: dict[str, tuple[str, Any]] = {}
            for s in ("A", "B"):
                st = self.state_for(s, t)
                t0 = time.perf_counter()
                try:
                    a = self.bots[s].on_turn(st, self.ms[s], {})
                except Exception:
                    a = None
                    self.crashes[s] += 1
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.times_ms[s].append(dt_ms)

                legal = self.legal(s)
                ok = False
                if a is not None:
                    if a.kind == "MOVE" and a.dir in DIR_DELTAS:
                        dr, dc = DIR_DELTAS[a.dir]
                        tgt = (self.pos[s][0] + dr, self.pos[s][1] + dc)
                        ok = tgt in legal
                        if ok:
                            acts[s] = ("M", tgt)
                    elif a.kind == "BOMB" and a.cd in (2, 3, 4, 5):
                        ok = self.has_bomb[s] and self.placed is None
                        if ok:
                            acts[s] = ("P", a.cd)
                if not ok:
                    acts[s] = ("M", self.rng.choice(legal))
                    self.invalid[s] += 1

            moves = {s: a[1] for s, a in acts.items() if a[0] == "M"}
            old = dict(self.pos)
            if len(moves) == 2 and moves["A"] == moves["B"]:
                tgt = moves["A"]
                self.trails.add(tgt)
                if tgt == CENTRE and self.pickup:
                    self.pickup = False
                    self.destroyed = True
            else:
                for s, tgt in moves.items():
                    self.trails.add(old[s])
                    self.pos[s] = tgt
                    if tgt == CENTRE and self.pickup:
                        self.pickup = False
                        self.has_bomb[s] = True

            for s, a in acts.items():
                if a[0] == "P":
                    self.placed = (self.pos[s], t, a[1], s)
                    self.has_bomb[s] = False

            if self.placed is not None and t == self.placed[1] + self.placed[2]:
                owner = self.placed[3]
                z = _zone(self.placed[0])
                self.trails -= z
                dead = [s for s in ("A", "B") if self.pos[s] in z]
                if owner in dead:
                    self.self_kills[owner] += 1
                self.placed = None
                if len(dead) == 2:
                    return None, "double blast", t
                if dead:
                    return ("B" if dead[0] == "A" else "A"), "blast", t

        return None, "timeout", max_turns


def wilson_ci(wins: int, losses: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    m = wins + losses
    if m == 0:
        return 0.5, 0.0, 1.0
    p = wins / m
    z2 = z * z
    denom = 1.0 + z2 / m
    center = (p + z2 / (2.0 * m)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * m)) / m)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def run_benchmark(bot1_name: str, bot2_name: str, total_games: int = 300) -> dict[str, Any]:
    b1 = load_bot(bot1_name)
    b2 = load_bot(bot2_name)

    seat_a_res = {"W": 0, "D": 0, "L": 0}
    seat_b_res = {"W": 0, "D": 0, "L": 0}
    b2_seat_a_res = {"W": 0, "D": 0, "L": 0}
    b2_seat_b_res = {"W": 0, "D": 0, "L": 0}
    reasons: dict[str, int] = {}

    times1: list[float] = []
    times2: list[float] = []
    inv1 = inv2 = 0
    crash1 = crash2 = 0
    sk1 = sk2 = 0

    pairs = total_games // 2
    remainder = total_games % 2

    # First half: bot1=A, bot2=B on fixed seeds 0..pairs-1 (+1 if odd)
    for i in range(pairs + remainder):
        g = SimGame({"A": b1, "B": b2}, random.Random(100000 + i))
        w, why, _ = g.play()
        reasons[why] = reasons.get(why, 0) + 1
        times1.extend(g.times_ms["A"])
        times2.extend(g.times_ms["B"])
        inv1 += g.invalid["A"]
        inv2 += g.invalid["B"]
        crash1 += g.crashes["A"]
        crash2 += g.crashes["B"]
        sk1 += g.self_kills["A"]
        sk2 += g.self_kills["B"]
        if w == "A":
            seat_a_res["W"] += 1
            b2_seat_b_res["L"] += 1
        elif w == "B":
            seat_a_res["L"] += 1
            b2_seat_b_res["W"] += 1
        else:
            seat_a_res["D"] += 1
            b2_seat_b_res["D"] += 1

    # Second half: bot1=B, bot2=A on the exact same board seeds
    for i in range(pairs):
        g = SimGame({"A": b2, "B": b1}, random.Random(100000 + i))
        w, why, _ = g.play()
        reasons[why] = reasons.get(why, 0) + 1
        times1.extend(g.times_ms["B"])
        times2.extend(g.times_ms["A"])
        inv1 += g.invalid["B"]
        inv2 += g.invalid["A"]
        crash1 += g.crashes["B"]
        crash2 += g.crashes["A"]
        sk1 += g.self_kills["B"]
        sk2 += g.self_kills["A"]
        if w == "B":
            seat_b_res["W"] += 1
            b2_seat_a_res["L"] += 1
        elif w == "A":
            seat_b_res["L"] += 1
            b2_seat_a_res["W"] += 1
        else:
            seat_b_res["D"] += 1
            b2_seat_a_res["D"] += 1

    w1 = seat_a_res["W"] + seat_b_res["W"]
    d1 = seat_a_res["D"] + seat_b_res["D"]
    l1 = seat_a_res["L"] + seat_b_res["L"]
    p1, lo1, hi1 = wilson_ci(w1, l1)
    ppg1 = (3 * w1 + d1) / total_games

    w2 = l1
    d2 = d1
    l2 = w1
    p2, lo2, hi2 = wilson_ci(w2, l2)
    ppg2 = (3 * w2 + d2) / total_games

    mean1 = (sum(times1) / len(times1)) if times1 else 0.0
    max1 = max(times1) if times1 else 0.0
    mean2 = (sum(times2) / len(times2)) if times2 else 0.0
    max2 = max(times2) if times2 else 0.0

    print(f"=== {bot1_name} vs {bot2_name} ({total_games} games) ===", flush=True)
    print(
        f"  {bot1_name}: W{w1} D{d1} L{l1} | seat A: W{seat_a_res['W']}/D{seat_a_res['D']}/L{seat_a_res['L']} "
        f"| seat B: W{seat_b_res['W']}/D{seat_b_res['D']}/L{seat_b_res['L']}",
        flush=True,
    )
    print(
        f"    decisive win rate: {p1 * 100:.2f}% (95% Wilson CI [{lo1 * 100:.2f}%, {hi1 * 100:.2f}%]) | ppg: {ppg1:.3f}",
        flush=True,
    )
    print(
        f"    timing: mean {mean1:.2f} ms, max {max1:.2f} ms | invalid: {inv1}, crashes: {crash1}, self_kills: {sk1}",
        flush=True,
    )
    print(
        f"  {bot2_name}: W{w2} D{d2} L{l2} | seat A: W{b2_seat_a_res['W']}/D{b2_seat_a_res['D']}/L{b2_seat_a_res['L']} "
        f"| seat B: W{b2_seat_b_res['W']}/D{b2_seat_b_res['D']}/L{b2_seat_b_res['L']}",
        flush=True,
    )
    print(
        f"    decisive win rate: {p2 * 100:.2f}% (95% Wilson CI [{lo2 * 100:.2f}%, {hi2 * 100:.2f}%]) | ppg: {ppg2:.3f}",
        flush=True,
    )
    print(
        f"    timing: mean {mean2:.2f} ms, max {max2:.2f} ms | invalid: {inv2}, crashes: {crash2}, self_kills: {sk2}",
        flush=True,
    )
    print(f"  reasons: {reasons}", flush=True)

    return {
        "w1": w1, "d1": d1, "l1": l1,
        "decisive_p1": p1, "ci_lo": lo1, "ci_hi": hi1, "ppg1": ppg1, "ppg2": ppg2,
        "mean1_ms": mean1, "max1_ms": max1,
        "invalid1": inv1, "crash1": crash1, "self_kills1": sk1,
    }


def run_known_scenarios(bot_name: str) -> dict[str, Any]:
    """Run reproduced edge-wall-in / uncollected-pickup seeds and synthetic edge/pickup checks."""
    bot = load_bot(bot_name)
    cases: list[tuple[str, str, int]] = [
        ("edge+uncollected_mm_1", "minimax", 100013),
        ("edge+uncollected_mm_2", "minimax", 100020),
        ("uncollected_pickup_mm", "minimax", 100002),
        ("edge+uncollected_gr_1", "greedy", 100018),
        ("bottom_edge_wall_gr_2", "greedy", 100039),
        ("edge_wall_v1_1", "play_v1", 100002),
        ("edge_wall_v1_2", "play_v1", 100004),
    ]
    wins = draws = losses = 0
    pickups_collected = 0
    pickup_games = 0
    print(f"=== Known-loss scenarios for {bot_name} ===", flush=True)
    for label, opp_name, seed in cases:
        opp = load_bot(opp_name)
        g = SimGame({"A": bot, "B": opp}, random.Random(seed))
        # Track whether bot collected pickup
        collected = [False]
        orig_play = g.play
        w, why, t = orig_play()
        if g.has_bomb["A"] or g.placed is not None:
            collected[0] = True
        if not g.pickup:
            pickup_games += 1
        if g.has_bomb["A"] or (g.placed is not None and g.placed[3] == "A"):
            pickups_collected += 1
        if w == "A":
            wins += 1
            res_str = "WIN"
        elif w == "B":
            losses += 1
            res_str = "LOSS"
        else:
            draws += 1
            res_str = "DRAW"
        print(
            f"  {label:28s} vs {opp_name:7s} (seed={seed}): {res_str:4s} t={t:2d} ({why}) "
            f"posA={g.pos['A']} posB={g.pos['B']} pickup_left={g.pickup}",
            flush=True,
        )

    # Synthetic safe-pickup check: A at (5,5), B at (0,0), pickup=True at (4,4)
    g_pk = SimGame({"A": bot, "B": load_bot("greedy")}, random.Random(42))
    g_pk.obstacles = {(0, 8), (8, 0)}
    g_pk.pos = {"A": (5, 5), "B": (0, 0)}
    g_pk.trails = set()
    g_pk.pickup = True
    g_pk.boards["A"] = BoardState.from_start(size=N, you="A", pos=(5, 5), opp_start=(0, 0), obstacles=sorted(g_pk.obstacles))
    g_pk.ms["A"] = bot.setup_match(
        StartInfo("syn1", "x", "A", N, (5, 5), (0, 0), sorted(g_pk.obstacles), 3000, 3), {}
    )
    st_pk = g_pk.state_for("A", 8)
    act_pk = bot.on_turn(st_pk, g_pk.ms["A"], {})
    picked_syn = act_pk.kind == "MOVE" and act_pk.dir == "NW"
    print(f"  synthetic_safe_pickup        A=(5,5) B=(0,0) pk=True -> act={act_pk.dir} (picked_centre={picked_syn})", flush=True)

    # Synthetic edge-escape check: A at (7,4), B at (5,4), trails at (6,2),(6,3),(6,5) -> must NOT step onto row 8
    g_ed = SimGame({"A": bot, "B": load_bot("minimax")}, random.Random(43))
    g_ed.obstacles = {(1, 1), (7, 7)}
    g_ed.pos = {"A": (7, 4), "B": (5, 4)}
    g_ed.trails = {(6, 2), (6, 3), (6, 5), (7, 3)}
    g_ed.pickup = True
    g_ed.boards["A"] = BoardState.from_start(size=N, you="A", pos=(7, 4), opp_start=(5, 4), obstacles=sorted(g_ed.obstacles))
    g_ed.ms["A"] = bot.setup_match(
        StartInfo("syn2", "x", "A", N, (7, 4), (5, 4), sorted(g_ed.obstacles), 3000, 3), {}
    )
    st_ed = g_ed.state_for("A", 10)
    act_ed = bot.on_turn(st_ed, g_ed.ms["A"], {})
    tgt_ed = g_ed.boards["A"].simulate_move(act_ed.dir) if act_ed.kind == "MOVE" else None
    avoided_bottom_edge = tgt_ed is not None and tgt_ed[0] < 8
    print(f"  synthetic_edge_escape        A=(7,4) B=(5,4) -> act={act_ed.dir} tgt={tgt_ed} (avoided_row8={avoided_bottom_edge})", flush=True)
    print(f"  Summary: W{wins} D{draws} L{losses} of {len(cases)} | safe_pickup={picked_syn} | avoided_edge={avoided_bottom_edge}", flush=True)
    return {"w": wins, "d": draws, "l": losses, "picked_syn": picked_syn, "avoided_edge": avoided_bottom_edge}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "scenarios":
        target = sys.argv[2] if len(sys.argv) > 2 else "play_v3"
        run_known_scenarios(target)
    else:
        b1_arg = sys.argv[1] if len(sys.argv) > 1 else "play_v3"
        b2_arg = sys.argv[2] if len(sys.argv) > 2 else "play_v2"
        n_arg = int(sys.argv[3]) if len(sys.argv) > 3 else 300
        run_benchmark(b1_arg, b2_arg, n_arg)
