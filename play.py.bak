"""AgentWars Isolation Arena bot.

Strategy (simple, robust, no crashes):
  1. Only ever play legal moves; wrap everything in try/except with a safe fallback.
  2. Pick moves by "territory" (Voronoi): cells I can reach before the opponent,
     minus cells they reach first. Avoid dead ends.
  3. If the opponent is visible, look one step ahead over both players' moves.
  4. Track where the unseen opponent could be (belief set).
  5. Bomb: collect if convenient; only place it when the opponent provably
     cannot escape the 3x3 blast and I can. Always run away from placed bombs.
"""

from __future__ import annotations

import random
import time
from collections import deque
from typing import Any

from client import (
    Action,
    EndInfo,
    StartInfo,
    TurnState,
    move,
    place_bomb,
    run_agent,
)
from client.types import DIR_DELTAS

N = 9
CENTRE = (4, 4)
ALL_CELLS = [(r, c) for r in range(N) for c in range(N)]
NBRS: dict[tuple[int, int], list[tuple[int, int]]] = {
    (r, c): [
        (r + dr, c + dc)
        for dr, dc in DIR_DELTAS.values()
        if 0 <= r + dr < N and 0 <= c + dc < N
    ]
    for (r, c) in ALL_CELLS
}
DELTA_TO_DIR = {v: k for k, v in DIR_DELTAS.items()}

tournament_state: dict[str, Any] = {"matches": 0, "wins": 0, "draws": 0, "losses": 0}


# ---------------------------------------------------------------- helpers
def cheb(a, b) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def zone(p) -> set:
    return {(p[0] + dr, p[1] + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
            if 0 <= p[0] + dr < N and 0 <= p[1] + dc < N}


def bfs(sources, blocked) -> dict:
    dist = {s: 0 for s in sources}
    dq = deque(sources)
    while dq:
        c = dq.popleft()
        d = dist[c] + 1
        for n in NBRS[c]:
            if n not in dist and n not in blocked:
                dist[n] = d
                dq.append(n)
    return dist


def exits(cell, blocked) -> int:
    return sum(1 for n in NBRS[cell] if n not in blocked)


W_VOR = 0.3
W_SPACE = 1.0
W_EXITS = -0.3
W_CENT = 1.0


def evaluate(me_cell, opp_src, blocked) -> float:
    """Higher is better for me. Territory difference + room + not trapped."""
    dm = bfs((me_cell,), blocked)
    do = bfs(tuple(opp_src), blocked)
    mine = sum(1 for c, d in dm.items() if c not in do or d < do[c])
    theirs = sum(1 for c, d in do.items() if c not in dm or d < dm[c])
    ex = exits(me_cell, blocked)
    score = W_VOR * (mine - theirs) + W_SPACE * len(dm) + W_EXITS * ex - W_CENT * cheb(me_cell, CENTRE)
    if ex == 0:
        score -= 200
    if len(opp_src) == 1:
        (oc,) = tuple(opp_src)
        if exits(oc, blocked) == 0:
            score += 150
    return score


def find_escape(start, steps, blocked, bomb_cell, z) -> bool:
    """Is there a simple path of exactly `steps` moves from `start` ending outside zone z?"""
    if steps <= 0:
        return start not in z

    visited = {start}

    def dfs(cur, left) -> bool:
        if left == 0:
            return cur not in z
        for n in NBRS[cur]:
            if n in visited or n in blocked or n == bomb_cell:
                continue
            visited.add(n)
            ok = dfs(n, left - 1)
            visited.discard(n)
            if ok:
                return True
        return False

    return dfs(start, steps)


def expand(belief: set, blocked: set, steps: int = 1) -> set:
    for _ in range(max(0, steps)):
        nb = set(belief)
        for c in belief:
            nb.update(NBRS[c])
        nb -= blocked
        belief = nb
    return belief


# ---------------------------------------------------------------- match hooks
def setup_match(start: StartInfo, tournament_state: dict[str, Any]) -> dict[str, Any]:
    return {
        "match_id": start.match_id,
        "you": start.you,
        "rng": random.Random(),
        "belief": {tuple(start.opp_start)},
        "belief_t": None,
        "my_path": set(),
        "last_pos": tuple(start.pos),
        "my_bomb_pos": None,
        "my_cd": None,
        "opp_bomb_seen": False,
    }


def known_blocked(state: TurnState, ms: dict) -> set:
    b = state.board
    blocked = set(b.obstacles) | set(b.trails)
    for c in ms["my_path"]:
        if not b.in_vision(c[0], c[1]):
            blocked.add(c)
    if state.placed is not None:
        blocked.add(tuple(state.placed.pos))
    return blocked


def update_tracking(state: TurnState, ms: dict, blocked: set) -> None:
    pos = tuple(state.pos)
    if pos != ms["last_pos"]:
        ms["my_path"].add(ms["last_pos"])
        ms["last_pos"] = pos
    b = state.board

    if state.opp is not None:
        ms["belief"] = {tuple(state.opp)}
        ms["belief_t"] = state.t
        return

    steps = 1 if ms["belief_t"] is not None and state.t > ms["belief_t"] else 0
    if ms["belief_t"] is not None:
        steps = state.t - ms["belief_t"]
    ms["belief_t"] = state.t

    static_block = set(b.obstacles) | set(b.trails)
    belief = expand(ms["belief"], static_block, steps)

    # opponent placed a bomb: we learn exactly where they were at placement time
    p = state.placed
    if (p is not None and ms["my_bomb_pos"] != tuple(p.pos)
            and not ms["opp_bomb_seen"]):
        ms["opp_bomb_seen"] = True
        belief = expand({tuple(p.pos)}, static_block, state.t - p.pt - 1)

    belief = {c for c in belief if not b.in_vision(c[0], c[1])}
    if not belief:
        belief = {c for c in ALL_CELLS
                  if c not in blocked and not b.in_vision(c[0], c[1])}
    if not belief and b.opp_last_seen is not None:
        belief = {tuple(b.opp_last_seen)}
    ms["belief"] = belief


def filter_candidates(cands, state: TurnState, ms: dict, blocked: set):
    p = state.placed
    if p is None:
        return cands
    z = zone(p.pos)
    bomb_cell = tuple(p.pos)
    if ms["my_bomb_pos"] == bomb_cell:
        cd = p.cd if p.cd is not None else ms["my_cd"]
        if cd is None:
            cd = 5
        t_blast = p.pt + cd
        ok = [c for c in cands
              if find_escape(c[1], t_blast - state.t, blocked | {tuple(state.pos)},
                             bomb_cell, z)]
        return ok or cands
    out = [c for c in cands if c[1] not in z]
    if out:
        return out
    near = [c for c in cands
            if any(n not in z and n not in blocked for n in NBRS[c[1]])]
    return near or cands


def try_bomb(state: TurnState, ms: dict, blocked: set):
    """Place the bomb only if it provably kills and I can escape."""
    if not state.has_bomb or state.placed is not None or state.opp is None:
        return None
    me = tuple(state.pos)
    opp = tuple(state.opp)
    if cheb(me, opp) > 3:
        return None
    z = zone(me)
    for cd in (2, 3, 4, 5):
        dist = bfs((opp,), blocked | {me})
        outside = [d for c, d in dist.items() if c not in z]
        od = min(outside) if outside else None
        # opponent gets cd + 1 moves (first one is blind), I get cd moves
        if od is not None and od <= cd + 1:
            continue
        if find_escape(me, cd, blocked, me, z):
            return cd
    return None


def choose(state: TurnState, ms: dict) -> Action:
    rng: random.Random = ms["rng"]
    b = state.board
    me = tuple(state.pos)
    blocked = known_blocked(state, ms)
    update_tracking(state, ms, blocked)
    bomb_cell = tuple(state.placed.pos) if state.placed is not None else None

    cands = []
    for d in b.legal_moves():
        cell = b.simulate_move(d)
        if cell is None or cell == bomb_cell:
            continue
        cands.append((d, tuple(cell)))
    if not cands:
        legal = b.legal_moves()
        return move(legal[0] if legal else "N")

    cd = try_bomb(state, ms, blocked)
    if cd is not None:
        ms["my_bomb_pos"] = me
        ms["my_cd"] = cd
        return place_bomb(cd)

    pool = filter_candidates(cands, state, ms, blocked)

    t0 = time.perf_counter()
    budget = max(0.3, min(1.5, state.deadline_ms / 1000.0 * 0.4)) if state.deadline_ms else 0.8
    opp_visible = state.opp is not None
    opp_cells = {tuple(state.opp)} if opp_visible else set(ms["belief"])
    opp_min_cheb = min(cheb(c, CENTRE) for c in opp_cells) if opp_cells else 9
    pickup_open = state.pickup and not state.has_bomb and state.placed is None

    scored = []
    if opp_visible:
        opp = tuple(state.opp)
        opp_moves = [n for n in NBRS[opp] if n not in blocked and n != me] or [opp]
        for d, m in pool:
            vals = []
            for o in opp_moves:
                if o == m:  # both pick same square: nobody moves, square becomes a trail
                    vals.append(evaluate(me, {opp}, blocked | {m}))
                else:
                    vals.append(evaluate(m, {o}, blocked | {me, opp}))
                if time.perf_counter() - t0 > budget:
                    break
            val = 0.5 * min(vals) + 0.5 * (sum(vals) / len(vals))
            scored.append((d, m, val))
    else:
        nxt = expand(set(ms["belief"]), set(b.obstacles) | set(b.trails), 1)
        nxt.discard(me)
        if not nxt:
            nxt = set(ms["belief"]) or {CENTRE}
        for d, m in pool:
            scored.append((d, m, evaluate(m, nxt, blocked | {me})))

    best = None
    for d, m, val in scored:
        if pickup_open:
            if m == CENTRE:
                val += 6 if opp_min_cheb > 1 else 1
            elif cheb(me, CENTRE) <= opp_min_cheb:
                val += 0.8 * (cheb(me, CENTRE) - cheb(m, CENTRE))
        val += rng.random() * 0.01
        if best is None or val > best[0]:
            best = (val, d)
    return move(best[1])


def on_turn(state: TurnState, match_state: dict[str, Any],
            tournament_state: dict[str, Any]) -> Action:
    try:
        return choose(state, match_state)
    except Exception as exc:  # never crash: fall back to any legal move
        print("[agent] error:", repr(exc))
        try:
            legal = state.board.legal_moves()
            if state.placed is not None:
                bp = tuple(state.placed.pos)
                legal = [d for d in legal if state.board.simulate_move(d) != bp] or legal
            if legal:
                return move(random.choice(legal))
        except Exception:
            pass
        return move("N")


def on_match_end(end: EndInfo, match_state: dict[str, Any],
                 tournament_state: dict[str, Any]) -> None:
    tournament_state["matches"] += 1
    if end.is_draw:
        tournament_state["draws"] += 1
    elif end.is_win:
        tournament_state["wins"] += 1
    else:
        tournament_state["losses"] += 1


if __name__ == "__main__":
    run_agent(setup_match, on_turn, on_match_end, tournament_state)