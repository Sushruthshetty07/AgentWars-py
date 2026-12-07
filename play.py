"""AgentWars Isolation Arena bot.

Architecture (strictly compliant with 6-page Official Rules & client/ SDK):
  1. Exact fog-of-war memory & probabilistic opponent belief:
     - Tracks 5x5 vision freshness, bomb-cleared zones, pickup spawn/collision
       inference, placed-bomb countdown bounds, and a normalized 81-cell
       opponent probability distribution + visit-risk map.
  2. 11x11 padded bitboard engine (121-bit Python ints):
     - O(1) 8-neighbor dilation for connected components, BFS distances,
       Tarjan articulation points / split checks, and Voronoi territory.
  3. Three-regime decision pipeline (adaptive time budget within deadline_ms):
     - Regime 1 (Disconnected): 121-bit Longest-Path Solver (Warnsdorff +
       reachable & degree-1 upper-bound pruning + exact memoization for <=18
       cells) blended with 0.65*safe + 0.35*hard under unseen-trail uncertainty,
       plus breakout-bomb comparison when losing the survival race.
     - Regime 2 (Contested & Localized / Visible): Iterative-deepening
       simultaneous alpha-beta minimax (sorted moves, zero blind truncation)
       + exact small-endgame solver + IS-DUCT MCTS refinement.
     - Regime 3 (Contested in Fog of War): Simultaneous IS-DUCT MCTS
       (particle-sampled opponent positions & unseen trails from belief_prob,
       decoupled UCT bandits, heuristic-guided bitboard rollouts, and unified
       bitboard evaluation).
  4. Time-expanded adversarial bomb engine:
     - Kill bombs & breakout bombs verified with multi-turn collision and
       interception checks across T+1..T+cd (0 self-kills).
     - Active-bomb evasion maximizing survival horizon across hidden countdowns
       pt+2..pt+5 and post-blast reachable space.
"""

from __future__ import annotations

import math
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
from client.types import DIR_DELTAS, DIRECTIONS, Direction

N = 9
SIZE = N * N
CENTRE = (4, 4)
CENTRE_IDX = 4 * N + 4

PAD = 11
PAD_SIZE = PAD * PAD  # 121 bits: (r+1)*11 + (c+1), border bits always 0 in open_mask

DIR_LIST: tuple[Direction, ...] = DIRECTIONS
DELTA_TO_DIR: dict[tuple[int, int], Direction] = {v: k for k, v in DIR_DELTAS.items()}

NBRS_IDX: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        (r + dr) * N + (c + dc)
        for dr, dc in DIR_DELTAS.values()
        if 0 <= r + dr < N and 0 <= c + dc < N
    )
    for r in range(N)
    for c in range(N)
)

NBR_DIRS: tuple[tuple[tuple[Direction, int], ...], ...] = tuple(
    tuple(
        (d, (r + dr) * N + (c + dc))
        for d, (dr, dc) in DIR_DELTAS.items()
        if 0 <= r + dr < N and 0 <= c + dc < N
    )
    for r in range(N)
    for c in range(N)
)

ZONE_IDX: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        (r + dr) * N + (c + dc)
        for dr in (-1, 0, 1)
        for dc in (-1, 0, 1)
        if 0 <= r + dr < N and 0 <= c + dc < N
    )
    for r in range(N)
    for c in range(N)
)
ZONE_SET: tuple[frozenset[int], ...] = tuple(frozenset(z) for z in ZONE_IDX)

VISION_IDX: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        (r + dr) * N + (c + dc)
        for dr in range(-2, 3)
        for dc in range(-2, 3)
        if 0 <= r + dr < N and 0 <= c + dc < N
    )
    for r in range(N)
    for c in range(N)
)
VISION_SET: tuple[frozenset[int], ...] = tuple(frozenset(v) for v in VISION_IDX)

CHEB: tuple[tuple[int, ...], ...] = tuple(
    tuple(max(abs(i // N - j // N), abs(i % N - j % N)) for j in range(SIZE))
    for i in range(SIZE)
)

# 11x11 padded bitboard lookup tables
PBIT: tuple[int, ...] = tuple(
    1 << ((i // N + 1) * PAD + (i % N + 1)) for i in range(SIZE)
)
INNER_MASK: int = sum(PBIT)

_pad_to_idx = [-1] * PAD_SIZE
for _i in range(SIZE):
    _pad_to_idx[( _i // N + 1) * PAD + (_i % N + 1)] = _i
PAD_TO_IDX: tuple[int, ...] = tuple(_pad_to_idx)

PNBR_MASK: tuple[int, ...] = tuple(
    sum(PBIT[nb] for nb in NBRS_IDX[i]) for i in range(SIZE)
)
PZONE_MASK: tuple[int, ...] = tuple(
    sum(PBIT[z] for z in ZONE_IDX[i]) for i in range(SIZE)
)
PVISION_MASK: tuple[int, ...] = tuple(
    sum(PBIT[v] for v in VISION_IDX[i]) for i in range(SIZE)
)

# Unified evaluation weights
W_SAFE_SPACE = 0.12
W_EXP_SPACE = 0.96
W_SPLIT_PEN = 0.30
W_VOR_VIS = 0.54
W_VOR_HID = 0.30
W_MOB = 0.44
W_CENT_ACTIVE = 0.24

tournament_state: dict[str, Any] = {
    "matches": 0,
    "wins": 0,
    "draws": 0,
    "losses": 0,
    "opp_pickup_obs": 0,
    "opp_pickup_trials": 0,
}


def rc_to_idx(r: int, c: int) -> int:
    return r * N + c


# ------------------------------------------------------------ Bitboard helpers
def bb_dilate(m: int, open_mask: int) -> int:
    """One 8-connected step from mask `m` constrained to `open_mask`."""
    h = m | (m << 1) | (m >> 1)
    return (h | (h << PAD) | (h >> PAD)) & open_mask


def bb_reach(start_mask: int, open_mask: int) -> int:
    """Return bitmask of all cells reachable from `start_mask` inside `open_mask`."""
    seen = start_mask
    front = start_mask
    while front:
        h = front | (front << 1) | (front >> 1)
        nxt = ((h | (h << PAD) | (h >> PAD)) & open_mask) & ~seen
        if not nxt:
            break
        seen |= nxt
        front = nxt
    return seen


def bb_voronoi_counts(me: int, opp: int, open_mask: int) -> tuple[int, int, int, int, bool]:
    """Simultaneous bitboard BFS returning (my_vor, opp_vor, my_space, opp_space, connected)."""
    fm = PBIT[me]
    fo = PBIT[opp]
    seen_m = fm
    seen_o = fo
    seen_all = fm | fo
    my_vor = 0
    opp_vor = 0
    connected = False

    while fm or fo:
        if fm:
            hm = fm | (fm << 1) | (fm >> 1)
            nm = ((hm | (hm << PAD) | (hm >> PAD)) & open_mask) & ~seen_m
        else:
            nm = 0
        if fo:
            ho = fo | (fo << 1) | (fo >> 1)
            no = ((ho | (ho << PAD) | (ho >> PAD)) & open_mask) & ~seen_o
        else:
            no = 0
        if not nm and not no:
            break

        seen_m |= nm
        seen_o |= no

        if nm & seen_o or no & seen_m or (nm & no):
            connected = True

        nm_new = nm & ~seen_all
        no_new = no & ~seen_all
        both = nm_new & no_new
        my_vor += (nm_new ^ both).bit_count()
        opp_vor += (no_new ^ both).bit_count()
        seen_all |= nm_new | no_new

        fm = nm
        fo = no

    return my_vor, opp_vor, (seen_m ^ PBIT[me]).bit_count(), (seen_o ^ PBIT[opp]).bit_count(), connected


def bb_dist_to_target(start: int, target: int, open_mask: int) -> int:
    """Shortest distance from `start` to `target` through `open_mask`, or -1."""
    if start == target:
        return 0
    tgt_bit = PBIT[target]
    if not (open_mask & tgt_bit):
        return -1
    seen = PBIT[start]
    front = seen
    d = 0
    while front:
        d += 1
        h = front | (front << 1) | (front >> 1)
        nxt = ((h | (h << PAD) | (h >> PAD)) & open_mask) & ~seen
        if not nxt:
            return -1
        if nxt & tgt_bit:
            return d
        seen |= nxt
        front = nxt
    return -1


def mask_from_blocked(blocked: list[bool]) -> int:
    """Return 121-bit open_mask (1 for unblocked board cells, 0 for blocked/border)."""
    m = INNER_MASK
    for i in range(SIZE):
        if blocked[i]:
            m &= ~PBIT[i]
    return m


# Reusable scratch buffers for array BFS (used in detailed root evaluation & credit sums)
_BFS_STAMP = [0] * SIZE
_STAMP_ID = 0


def bfs_dist(sources: tuple[int, ...], blocked: list[bool]) -> list[int]:
    """Return distance array (-1 if unreachable) from `sources` avoiding `blocked`."""
    global _STAMP_ID
    _STAMP_ID += 1
    sid = _STAMP_ID
    dist = [-1] * SIZE
    dq: deque[int] = deque()
    for s in sources:
        if not blocked[s] and _BFS_STAMP[s] != sid:
            _BFS_STAMP[s] = sid
            dist[s] = 0
            dq.append(s)
    while dq:
        c = dq.popleft()
        nd = dist[c] + 1
        for nb in NBRS_IDX[c]:
            if not blocked[nb] and _BFS_STAMP[nb] != sid:
                _BFS_STAMP[nb] = sid
                dist[nb] = nd
                dq.append(nb)
    return dist


def bfs_count(start: int, blocked: list[bool]) -> int:
    """Fast connected-component size from `start` avoiding `blocked`."""
    if blocked[start]:
        return 0
    global _STAMP_ID
    _STAMP_ID += 1
    sid = _STAMP_ID
    _BFS_STAMP[start] = sid
    dq: deque[int] = deque((start,))
    cnt = 1
    while dq:
        c = dq.popleft()
        for nb in NBRS_IDX[c]:
            if not blocked[nb] and _BFS_STAMP[nb] != sid:
                _BFS_STAMP[nb] = sid
                cnt += 1
                dq.append(nb)
    return cnt


def safe_pocket_and_frontier(
    start: int, safe_blocked: list[bool], hard_blocked: list[bool]
) -> tuple[int, int]:
    """Return (confirmed_safe_count, distinct_unverified_frontier_cells)."""
    if safe_blocked[start]:
        return 0, 0
    global _STAMP_ID
    _STAMP_ID += 1
    sid = _STAMP_ID
    _BFS_STAMP[start] = sid
    dq: deque[int] = deque((start,))
    safe_cnt = 1
    frontier = 0
    while dq:
        c = dq.popleft()
        for nb in NBRS_IDX[c]:
            if _BFS_STAMP[nb] == sid:
                continue
            if not safe_blocked[nb]:
                _BFS_STAMP[nb] = sid
                safe_cnt += 1
                dq.append(nb)
            elif not hard_blocked[nb]:
                _BFS_STAMP[nb] = sid
                frontier += 1
    return safe_cnt, frontier


def count_exits(cell: int, blocked: list[bool]) -> int:
    return sum(1 for nb in NBRS_IDX[cell] if not blocked[nb])


def tarjan_cut_info(start: int, open_mask: int) -> tuple[int, int, int]:
    """Compute post-move best component stats when stepping onto `start`.

    Returns (reach_cnt_from_start_excl_start, best_subcomp_cnt, split_loss).
    Runs in O(V+E) single pass over the reachable component.
    """
    adj_nbs = [nb for nb in NBRS_IDX[start] if open_mask & PBIT[nb]]
    if not adj_nbs:
        return 0, 0, 0
    avail = open_mask & ~PBIT[start]
    if len(adj_nbs) == 1:
        comp = bb_reach(PBIT[adj_nbs[0]], avail)
        cnt = comp.bit_count()
        return cnt, cnt, 0

    first_comp = bb_reach(PBIT[adj_nbs[0]], avail)
    first_cnt = first_comp.bit_count()
    # Fast check: if all open neighbors lie in first_comp, there is NO split at `start`
    if all(first_comp & PBIT[nb] for nb in adj_nbs[1:]):
        return first_cnt, first_cnt, 0

    total_cnt = first_cnt
    best_cnt = first_cnt
    seen = first_comp
    for nb in adj_nbs[1:]:
        b = PBIT[nb]
        if seen & b:
            continue
        sub = bb_reach(b, avail)
        sc = sub.bit_count()
        total_cnt += sc
        if sc > best_cnt:
            best_cnt = sc
        seen |= sub
    return total_cnt, best_cnt, total_cnt - best_cnt


def expand_belief(belief: set[int], blocked: list[bool], steps: int) -> set[int]:
    for _ in range(max(0, steps)):
        nb_set: set[int] = set(belief)
        for c in belief:
            for nb in NBRS_IDX[c]:
                if not blocked[nb]:
                    nb_set.add(nb)
        belief = nb_set
    return belief


# -------------------------------------------------- Longest-Path Solver (81-bit)
def bb_longest_path(
    start: int,
    open_mask: int,
    node_budget: int = 5000,
    deadline: float | None = None,
) -> tuple[int, bool]:
    """Compute longest simple path (number of moves >= 0) from `start` inside `open_mask`.

    Uses Warnsdorff ordering, reachable-component + degree-1 dead-end upper-bound
    pruning, and exact memoization on small reachable subcomponents.
    Returns (best_moves, is_exact).
    """
    avail0 = open_mask & ~PBIT[start]
    comp0 = bb_reach(PBIT[start], avail0) & ~PBIT[start]
    comp_cnt = comp0.bit_count()
    if comp_cnt == 0:
        return 0, True
    if comp_cnt == 1:
        return 1, True

    best = 0
    nodes = 0
    aborted = False
    exact_memo: dict[tuple[int, int], int] = {}

    def upper_bound(cur: int, reach: int) -> int:
        cnt = reach.bit_count()
        if cnt <= 2:
            return cnt
        # Count cells in `reach` not adjacent to `cur` that have <= 1 neighbor in `reach`.
        # Any such cell can only be entered as the terminal vertex of a simple path.
        dead_ends = 0
        non_adj = reach & ~PNBR_MASK[cur]
        m = non_adj
        while m:
            lsb = m & -m
            idx = PAD_TO_IDX[lsb.bit_length() - 1]
            m ^= lsb
            if (PNBR_MASK[idx] & reach).bit_count() <= 1:
                dead_ends += 1
        if dead_ends > 1:
            return cnt - (dead_ends - 1)
        return cnt

    def dfs(cur: int, depth: int, avail: int) -> int:
        nonlocal best, nodes, aborted
        if depth > best:
            best = depth
        if nodes >= node_budget or (deadline is not None and (nodes & 63) == 0 and time.perf_counter() >= deadline):
            aborted = True
            return 0
        nodes += 1

        reach = bb_reach(PBIT[cur], avail) & ~PBIT[cur]
        if not reach:
            return 0

        rcnt = reach.bit_count()
        if rcnt <= 16:
            key = (cur, reach)
            cached = exact_memo.get(key)
            if cached is not None:
                if depth + cached > best:
                    best = depth + cached
                return cached

        ub = upper_bound(cur, reach)
        if depth + ub <= best and rcnt > 16:
            return 0

        nbr_bits = PNBR_MASK[cur] & reach
        cands: list[tuple[int, int]] = []
        m = nbr_bits
        while m:
            lsb = m & -m
            nb = PAD_TO_IDX[lsb.bit_length() - 1]
            m ^= lsb
            deg = (PNBR_MASK[nb] & reach).bit_count()
            cands.append((deg, nb))
        cands.sort()

        local_best = 0
        nodes_before = nodes
        for _, nb in cands:
            rem = dfs(nb, depth + 1, reach & ~PBIT[nb]) + 1
            if rem > local_best:
                local_best = rem
            if aborted:
                break
            if local_best >= ub:
                break

        if not aborted and rcnt <= 16 and nodes - nodes_before >= 0:
            exact_memo[(cur, reach)] = local_best
        return local_best

    res = dfs(start, 0, comp0)
    return max(best, res), not aborted


def longest_path_score(start: int, blocked: list[bool], node_budget: int = 1500) -> int:
    """Return survival turns (1 + moves) in component from `start`."""
    if blocked[start]:
        return 0
    open_mask = mask_from_blocked(blocked)
    moves, _ = bb_longest_path(start, open_mask, node_budget=node_budget)
    return 1 + moves


# --------------------------------------------------- Bomb Escape & Verification
def find_escape_path(
    start: int,
    steps: int,
    blocked: list[bool],
    bomb_idx: int,
    zset: frozenset[int],
) -> list[int] | None:
    """Return a simple path of `steps` moves from `start` ending outside `zset`, or None."""
    if steps <= 0:
        return [] if start not in zset else None

    visited = [False] * SIZE
    visited[start] = True
    path: list[int] = []

    def dfs(cur: int, left: int) -> bool:
        if left == 0:
            return cur not in zset
        nbrs = NBRS_IDX[cur]
        if left == 1:
            for nb in nbrs:
                if nb not in zset and not visited[nb] and not blocked[nb] and nb != bomb_idx:
                    path.append(nb)
                    return True
            return False
        ordered = sorted(
            (nb for nb in nbrs if not visited[nb] and not blocked[nb] and nb != bomb_idx),
            key=lambda x: (x in zset, -CHEB[x][bomb_idx]),
        )
        for nb in ordered:
            visited[nb] = True
            path.append(nb)
            if dfs(nb, left - 1):
                return True
            path.pop()
            visited[nb] = False
        return False

    if dfs(start, steps):
        return path
    return None


def _adversarial_escape_exists(
    me_start: int,
    opp_start: int,
    cd: int,
    blocked: list[bool],
    bomb_idx: int,
    zset: frozenset[int],
    node_limit: int = 700,
) -> bool:
    """Verify whether `me` can escape `zset` in `cd` turns against an adversarial opponent.

    At turn `s = 1..cd`, both players choose simultaneously. Same-square collisions
    block the target square and leave both agents in place. After `cd` moves,
    `me` must stand outside `zset` and not be immediately dead on turn `cd+1`.
    """
    init_mask = mask_from_blocked(blocked) & ~PBIT[bomb_idx] & ~PBIT[me_start]
    # Fast sufficient check: if there is a path where opponent distance > step at every step,
    # opponent can never intercept or collide with us!
    do = bfs_dist((opp_start,), blocked)
    visited = [False] * SIZE
    visited[me_start] = True

    def fast_uninterceptable(cur: int, step: int) -> bool:
        if step == cd:
            return cur not in zset
        nxt_s = step + 1
        cands = [
            nb for nb in NBRS_IDX[cur]
            if not visited[nb] and (init_mask & PBIT[nb])
            and (do[nb] < 0 or do[nb] > nxt_s)
            and (nxt_s < cd or nb not in zset)
        ]
        cands.sort(key=lambda x: (x in zset, -CHEB[x][bomb_idx]))
        for nb in cands:
            visited[nb] = True
            if fast_uninterceptable(nb, nxt_s):
                return True
            visited[nb] = False
        return False

    if fast_uninterceptable(me_start, 0):
        return True

    # Otherwise run bounded simultaneous minimax over turns 1..cd
    nodes = 0

    def sim_ok(m_pos: int, o_pos: int, step: int, avail: int) -> bool:
        nonlocal nodes
        if step == cd:
            return m_pos not in zset
        if nodes >= node_limit:
            return False
        nodes += 1
        nxt_s = step + 1
        m_moves = [
            nb for nb in NBRS_IDX[m_pos]
            if (avail & PBIT[nb]) and nb != o_pos and (nxt_s < cd or nb not in zset)
        ]
        if not m_moves:
            return False
        m_moves.sort(key=lambda x: (x in zset, -CHEB[x][bomb_idx]))
        o_moves = [nb for nb in NBRS_IDX[o_pos] if (avail & PBIT[nb]) and nb != m_pos]
        if not o_moves:
            # Opponent stuck before blast -> we still need any escape path
            o_moves = [o_pos]

        for mm in m_moves:
            all_o_ok = True
            for om in o_moves:
                if om == mm:
                    # Collision: neither moves, target becomes blocked
                    if not sim_ok(m_pos, o_pos, nxt_s, avail & ~PBIT[mm]):
                        all_o_ok = False
                        break
                else:
                    if not sim_ok(mm, om, nxt_s, avail & ~PBIT[mm] & ~PBIT[om]):
                        all_o_ok = False
                        break
            if all_o_ok:
                return True
        return False

    return sim_ok(me_start, opp_start, 0, init_mask & ~PBIT[opp_start])


def find_best_escape_post_space(
    start: int,
    steps: int,
    blocked: list[bool],
    bomb_idx: int,
    zset: frozenset[int],
    post_blocked: list[bool],
    cell_credit: list[float] | None = None,
) -> tuple[list[int] | None, float]:
    """Find an escape path of `steps` moves maximizing credit-weighted post-blast space."""
    if steps <= 0:
        if start not in zset:
            if cell_credit is None:
                return [], float(bfs_count(start, post_blocked))
            dm = bfs_dist((start,), post_blocked)
            return [], sum(cell_credit[c] for c in range(SIZE) if dm[c] >= 0)
        return None, 0.0

    visited = [False] * SIZE
    visited[start] = True
    cur_path: list[int] = []
    best_path: list[int] | None = None
    best_score = -1.0
    nodes = 0
    node_limit = 550

    def dfs(cur: int, left: int) -> None:
        nonlocal best_path, best_score, nodes
        if nodes >= node_limit:
            return
        nodes += 1
        if left == 0:
            if cur not in zset:
                added: list[int] = []
                for p in cur_path[:-1]:
                    if p not in zset and not post_blocked[p]:
                        post_blocked[p] = True
                        added.append(p)
                if cell_credit is None:
                    sp = float(bfs_count(cur, post_blocked))
                else:
                    dm = bfs_dist((cur,), post_blocked)
                    sp = sum(cell_credit[c] for c in range(SIZE) if dm[c] >= 0)
                for p in added:
                    post_blocked[p] = False
                if sp > best_score:
                    best_score = sp
                    best_path = list(cur_path)
            return
        nbrs = sorted(
            (nb for nb in NBRS_IDX[cur] if not visited[nb] and not blocked[nb] and nb != bomb_idx),
            key=lambda x: (x in zset, -CHEB[x][bomb_idx]),
        )
        for nb in nbrs:
            if left == 1 and nb in zset:
                continue
            visited[nb] = True
            cur_path.append(nb)
            dfs(nb, left - 1)
            cur_path.pop()
            visited[nb] = False

    dfs(start, steps)
    return best_path, best_score


def _max_safe_bomb_step(
    start: int,
    must_out_from: int,
    steps_to_end: int,
    hard_blocked: list[bool],
    me: int,
    bomb_idx: int,
    zset: frozenset[int],
) -> int:
    """Return max step s in [-1..steps_to_end] reachable while staying outside zset for all s >= must_out_from."""
    if must_out_from == 0 and start in zset:
        return -1
    if steps_to_end == 0:
        return 0
    visited = [False] * SIZE
    visited[me] = True
    visited[start] = True
    nodes = 0
    node_limit = 600

    def dfs(cur: int, step: int) -> int:
        nonlocal nodes
        if step == steps_to_end:
            return steps_to_end
        if nodes >= node_limit:
            return step
        nodes += 1
        nxt_step = step + 1
        best = step
        cands = [
            nb for nb in NBRS_IDX[cur]
            if not visited[nb] and not hard_blocked[nb] and nb != bomb_idx
            and not (nxt_step >= must_out_from and nb in zset)
        ]
        if len(cands) > 1:
            cands.sort(key=lambda x: (x in zset, -CHEB[x][bomb_idx]))
        for nb in cands:
            visited[nb] = True
            res = dfs(nb, nxt_step)
            visited[nb] = False
            if res > best:
                best = res
                if best == steps_to_end:
                    return best
        return best

    return dfs(start, 0)


def filter_bomb_candidates(
    cands: list[tuple[Direction, int]],
    state: TurnState,
    ms: dict[str, Any],
    hard_blocked: list[bool],
) -> tuple[list[tuple[Direction, int]], bool]:
    """Filter candidate moves for surviving an active placed bomb."""
    p = state.placed
    if p is None:
        return cands, False

    me = rc_to_idx(*state.pos)
    bomb_idx = rc_to_idx(*p.pos)
    zset = ZONE_SET[bomb_idx]

    if ms["my_bomb_pos"] == bomb_idx or p.cd is not None:
        cd = p.cd if p.cd is not None else (ms["my_cd"] if ms["my_cd"] is not None else 5)
        rem = p.pt + cd - state.t
        was_me = hard_blocked[me]
        hard_blocked[me] = True
        try:
            ok = [
                c for c in cands
                if find_escape_path(c[1], rem, hard_blocked, bomb_idx, zset) is not None
            ]
        finally:
            hard_blocked[me] = was_me
        return (ok if ok else cands), (rem <= 1)

    t_min = p.pt + 2
    t_max = p.pt + 5
    if state.t >= t_max:
        out = [c for c in cands if c[1] not in zset]
        if out:
            return out, True
        return cands, False

    steps_to_end = t_max - state.t
    must_out_from = max(0, t_min - state.t)
    scored_steps: list[tuple[int, tuple[Direction, int]]] = []
    for c in cands:
        s = _max_safe_bomb_step(
            c[1], must_out_from, steps_to_end, hard_blocked, me, bomb_idx, zset
        )
        scored_steps.append((s, c))
    best_step = max(s for s, _ in scored_steps)
    if best_step >= 0:
        ok = [c for s, c in scored_steps if s == best_step]
        if ok:
            return ok, False
    return cands, False


# ----------------------------------------------------------- Match State & Sync
def setup_match(start: StartInfo, tournament_state: dict[str, Any]) -> dict[str, Any]:
    obs = {rc_to_idx(r, c) for r, c in start.obstacles}
    obs_mask = 0
    for i in obs:
        obs_mask |= PBIT[i]
    pos_idx = rc_to_idx(*start.pos)
    opp_idx = rc_to_idx(*start.opp_start)
    opp_touched = [-1] * SIZE
    opp_touched[opp_idx] = 1
    opp_visit_risk = [0.0] * SIZE
    opp_visit_risk[opp_idx] = 1.0
    belief_prob = [0.0] * SIZE
    belief_prob[opp_idx] = 1.0
    return {
        "match_id": start.match_id,
        "you": start.you,
        "turn_timeout_ms": start.turn_timeout_ms,
        "rng": random.Random(),
        "obstacles": obs,
        "obs_mask": obs_mask,
        "known_trails": set(),
        "last_seen": [0] * SIZE,
        "opp_touched": opp_touched,
        "opp_visit_risk": opp_visit_risk,
        "belief": {opp_idx},
        "belief_prob": belief_prob,
        "belief_t": None,
        "last_pos": pos_idx,
        "intended_move": None,
        "my_bomb_pos": None,
        "my_cd": None,
        "opp_bomb_seen": False,
        "opp_has_bomb": False,
        "prev_pickup": False,
        "prev_placed": None,
        "bomb_ever_appeared": False,
        "pickup_destroyed": False,
        "opp_pickup_recorded": False,
    }


def _propagate_belief_prob(
    prob: list[float],
    static_block: list[bool],
    steps: int,
    pickup_active: bool,
    bomb_pending: bool,
    opp_pickup_bias: float,
) -> list[float]:
    """Propagate 81-cell opponent probability distribution by `steps` turns."""
    cur = prob
    for _ in range(max(0, steps)):
        nxt = [0.0] * SIZE
        for u in range(SIZE):
            pu = cur[u]
            if pu <= 1e-9:
                continue
            weights: list[tuple[int, float]] = []
            w_sum = 0.0
            for v in NBRS_IDX[u]:
                if static_block[v]:
                    continue
                deg = sum(1 for nb2 in NBRS_IDX[v] if not static_block[nb2])
                w = 1.0 + 0.35 * deg
                if pickup_active or bomb_pending:
                    if v == CENTRE_IDX:
                        w *= 1.0 + 1.4 * opp_pickup_bias
                    elif CHEB[v][CENTRE_IDX] < CHEB[u][CENTRE_IDX]:
                        w *= 1.0 + 0.55 * opp_pickup_bias
                weights.append((v, w))
                w_sum += w
            if w_sum > 0.0:
                inv = pu / w_sum
                for v, w in weights:
                    nxt[v] += w * inv
            else:
                nxt[u] += pu
        cur = nxt
    return cur


def sync_memory(state: TurnState, ms: dict[str, Any], tournament_state: dict[str, Any]) -> tuple[list[bool], list[bool], list[float]]:
    """Synchronize fog-of-war board memory, bomb blasts, and probabilistic belief."""
    b = state.board
    t = state.t
    me = rc_to_idx(*state.pos)
    obs: set[int] = ms["obstacles"]
    known_trails: set[int] = ms["known_trails"]
    last_seen: list[int] = ms["last_seen"]
    opp_touched: list[int] = ms["opp_touched"]
    opp_visit_risk: list[float] = ms["opp_visit_risk"]

    # Detect bomb explosion from previous turn (placed -> None)
    prev_placed = ms["prev_placed"]
    if prev_placed is not None and state.placed is None:
        for zc in ZONE_IDX[prev_placed]:
            known_trails.discard(zc)
            opp_visit_risk[zc] = 0.0
            if last_seen[zc] < t - 1:
                last_seen[zc] = t - 1

    if state.placed is None:
        ms["my_bomb_pos"] = None
        ms["my_cd"] = None
        ms["prev_placed"] = None
    else:
        ms["prev_placed"] = rc_to_idx(*state.placed.pos)

    if state.pickup or state.has_bomb or state.placed is not None:
        ms["bomb_ever_appeared"] = True

    # Sync 5x5 vision window trails & freshness
    vis_trails = {rc_to_idx(r, c) for r, c in state.trails}
    for vc in VISION_IDX[me]:
        last_seen[vc] = t
        if vc in vis_trails:
            known_trails.add(vc)
            opp_visit_risk[vc] = 0.0
        else:
            known_trails.discard(vc)
            opp_visit_risk[vc] = 0.0
    known_trails.update(vis_trails)

    if state.pickup:
        known_trails.discard(CENTRE_IDX)
        opp_visit_risk[CENTRE_IDX] = 0.0

    # Detect if opponent picked up or collided on the bomb at (4,4) last turn
    opp_picked_up_now = False
    collided_on_centre = False
    if ms["prev_pickup"] and not state.pickup and not state.has_bomb and state.placed is None:
        if ms["intended_move"] == CENTRE_IDX and me != CENTRE_IDX:
            # Collision on (4,4) destroyed the pickup!
            collided_on_centre = True
            ms["pickup_destroyed"] = True
            known_trails.add(CENTRE_IDX)
        elif ms["intended_move"] != CENTRE_IDX:
            ms["opp_has_bomb"] = True
            opp_picked_up_now = True
            if not ms["opp_pickup_recorded"]:
                ms["opp_pickup_recorded"] = True
                tournament_state["opp_pickup_obs"] = tournament_state.get("opp_pickup_obs", 0) + 1
                tournament_state["opp_pickup_trials"] = tournament_state.get("opp_pickup_trials", 0) + 1
    ms["prev_pickup"] = state.pickup

    if t > 12 and not ms["bomb_ever_appeared"] and not state.pickup:
        # Pickup window passed without spawn (either centre stayed occupied or already resolved)
        pass

    hard_blocked = [False] * SIZE
    for i in obs:
        hard_blocked[i] = True
    for i in known_trails:
        hard_blocked[i] = True
    if state.placed is not None:
        hard_blocked[rc_to_idx(*state.placed.pos)] = True

    opp_trials = tournament_state.get("opp_pickup_trials", 0)
    opp_obs = tournament_state.get("opp_pickup_obs", 0)
    opp_pickup_bias = (opp_obs + 1.0) / (opp_trials + 2.0)
    bomb_pending = (t <= 12 and not ms["bomb_ever_appeared"] and not ms["pickup_destroyed"])

    belief_prob: list[float]
    if state.opp is not None:
        opp_idx = rc_to_idx(*state.opp)
        belief = {opp_idx}
        belief_prob = [0.0] * SIZE
        belief_prob[opp_idx] = 1.0
        ms["belief_t"] = t
    elif opp_picked_up_now:
        belief = {CENTRE_IDX}
        belief_prob = [0.0] * SIZE
        belief_prob[CENTRE_IDX] = 1.0
        ms["belief_t"] = t
    elif collided_on_centre:
        cand_nbrs = {
            nb for nb in NBRS_IDX[CENTRE_IDX]
            if not hard_blocked[nb] and nb != me and nb not in VISION_SET[me]
        }
        belief = cand_nbrs or {CENTRE_IDX}
        belief_prob = [0.0] * SIZE
        w = 1.0 / len(belief)
        for c in belief:
            belief_prob[c] = w
        ms["belief_t"] = t
    else:
        prev_t = ms["belief_t"]
        steps = (t - prev_t) if prev_t is not None else 0
        ms["belief_t"] = t
        if prev_t is not None and steps > 0:
            prev_prob: list[float] = ms["belief_prob"]
            for c in ms["belief"]:
                if prev_t > opp_touched[c]:
                    opp_touched[c] = prev_t
                if c not in VISION_SET[me]:
                    opp_visit_risk[c] = min(1.0, opp_visit_risk[c] + prev_prob[c])

        static_block = [False] * SIZE
        for i in obs:
            static_block[i] = True
        for i in known_trails:
            static_block[i] = True

        belief = expand_belief(ms["belief"], static_block, steps)
        belief_prob = _propagate_belief_prob(
            ms["belief_prob"], static_block, steps,
            state.pickup, bomb_pending, opp_pickup_bias,
        )

        p = state.placed
        keep_bomb_sq = -1
        if p is not None:
            p_idx = rc_to_idx(*p.pos)
            if ms["my_bomb_pos"] != p_idx:
                if t == p.pt + 1:
                    keep_bomb_sq = p_idx
                if not ms["opp_bomb_seen"]:
                    ms["opp_bomb_seen"] = True
                    ms["opp_has_bomb"] = False
                    rem_steps = max(0, t - p.pt - 1)
                    belief = expand_belief({p_idx}, static_block, rem_steps)
                    p_init = [0.0] * SIZE
                    p_init[p_idx] = 1.0
                    belief_prob = _propagate_belief_prob(
                        p_init, static_block, rem_steps, False, False, 0.0
                    )
                    if rem_steps >= 1:
                        belief.discard(p_idx)
                        belief_prob[p_idx] = 0.0

        vis_set = VISION_SET[me]
        filtered_belief: set[int] = set()
        for c in range(SIZE):
            if c in belief and c not in vis_set and c != me and (not hard_blocked[c] or c == keep_bomb_sq):
                filtered_belief.add(c)
            else:
                belief_prob[c] = 0.0

        if not filtered_belief:
            filtered_belief = {
                c for c in range(SIZE)
                if not hard_blocked[c] and c not in vis_set and c != me
            }
            if not filtered_belief and b.opp_last_seen is not None:
                filtered_belief = {rc_to_idx(*b.opp_last_seen)}
            belief_prob = [0.0] * SIZE
            if filtered_belief:
                w = 1.0 / len(filtered_belief)
                for c in filtered_belief:
                    belief_prob[c] = w
        else:
            s_prob = sum(belief_prob)
            if s_prob > 0.0:
                inv = 1.0 / s_prob
                for c in filtered_belief:
                    belief_prob[c] *= inv
            else:
                w = 1.0 / len(filtered_belief)
                for c in filtered_belief:
                    belief_prob[c] = w

        belief = filtered_belief

    for c in belief:
        if t > opp_touched[c]:
            opp_touched[c] = t
    ms["belief"] = belief
    ms["belief_prob"] = belief_prob
    ms["last_pos"] = me

    safe_blocked = list(hard_blocked)
    cell_credit = [1.0] * SIZE
    vis_set = VISION_SET[me]
    belief_sz = len(belief)
    for c in range(SIZE):
        if hard_blocked[c]:
            cell_credit[c] = 0.0
            continue
        if c in vis_set:
            continue
        if opp_touched[c] >= last_seen[c]:
            safe_blocked[c] = True
            risk = opp_visit_risk[c]
            if c in belief and belief_sz <= 6:
                cell_credit[c] = 0.68
            elif risk > 0.25:
                cell_credit[c] = max(0.58, 0.85 - 0.30 * risk)
            elif t - opp_touched[c] <= 3:
                cell_credit[c] = 0.84
            else:
                cell_credit[c] = 0.93

    return hard_blocked, safe_blocked, cell_credit


def choose_rep_opps(belief_prob: list[float], belief: set[int], me: int) -> list[int]:
    """Select up to 4 high-probability / strategically diverse representative opponent cells."""
    if len(belief) <= 4:
        return list(belief)
    bl = sorted(belief, key=lambda c: belief_prob[c], reverse=True)
    reps: list[int] = [bl[0]]
    closest_me = min(bl, key=lambda c: CHEB[c][me] - 2.0 * belief_prob[c])
    closest_c = min(bl, key=lambda c: CHEB[c][CENTRE_IDX] - 2.0 * belief_prob[c])
    # Weighted centroid
    tot = sum(belief_prob[c] for c in bl) or 1.0
    ar = sum((c // N) * belief_prob[c] for c in bl) / tot
    ac = sum((c % N) * belief_prob[c] for c in bl) / tot
    centroid = min(bl, key=lambda c: (c // N - ar) ** 2 + (c % N - ac) ** 2)
    for x in (centroid, closest_me, closest_c, bl[1] if len(bl) > 1 else bl[0]):
        if x not in reps:
            reps.append(x)
            if len(reps) >= 4:
                break
    return reps


# ----------------------------------------------- Exact Small Endgame (Fixed)
def exact_small_endgame(
    me: int,
    opp_cells: tuple[int, ...],
    blocked: list[bool],
    deadline: float,
    node_limit: int = 18000,
) -> Direction | None:
    """Iterative-deepening simultaneous minimax for small, localized endgames.

    Only called when our connected component + opponent's connected component
    has <= 22 open cells, `state.placed is None`, and `not state.has_bomb`.
    """
    opp_cells = tuple(dict.fromkeys(o for o in opp_cells if o != me and not blocked[o]))
    if not opp_cells or blocked[me]:
        return None

    open_mask = mask_from_blocked(blocked)
    my_comp = bb_reach(PBIT[me], open_mask)
    if not all(my_comp & PBIT[o] for o in opp_cells):
        return None
    if my_comp.bit_count() > 22:
        return None

    root_moves = [
        (d, nb) for d, nb in NBR_DIRS[me]
        if (open_mask & PBIT[nb]) and all(nb != o for o in opp_cells)
    ]
    if not root_moves:
        return None

    def legal(pos: int, other: int, avail: int) -> tuple[int, ...]:
        m = PNBR_MASK[pos] & avail & ~PBIT[other]
        res: list[int] = []
        while m:
            lsb = m & -m
            res.append(PAD_TO_IDX[lsb.bit_length() - 1])
            m ^= lsb
        return tuple(res)

    best_completed_dir: Direction | None = None
    nodes = 0
    aborted = False

    for max_depth in (6, 10, 14, 18):
        tt: dict[tuple[int, int, int, int], int] = {}

        def solve(a: int, b: int, avail: int, depth: int) -> int:
            nonlocal nodes, aborted
            nodes += 1
            if nodes > node_limit or (nodes & 63) == 0 and time.perf_counter() >= deadline:
                aborted = True
                return 0

            key = (a, b, avail, max_depth - depth)
            cached = tt.get(key)
            if cached is not None:
                return cached

            la = legal(a, b, avail)
            lb = legal(b, a, avail)
            if not la and not lb:
                return 0
            if not la:
                return -1000 + depth
            if not lb:
                return 1000 - depth

            comp_a = bb_reach(PBIT[a], avail)
            if not (comp_a & PBIT[b]):
                pa, _ = bb_longest_path(a, avail, node_budget=1800)
                pb, _ = bb_longest_path(b, avail, node_budget=1800)
                val = (
                    1000 - (depth + pb + 1) if pa > pb
                    else -1000 + (depth + pa + 1) if pa < pb
                    else 0
                )
                tt[key] = val
                return val

            if depth >= max_depth:
                pa, _ = bb_longest_path(a, avail & ~PBIT[b], node_budget=900)
                pb, _ = bb_longest_path(b, avail & ~PBIT[a], node_budget=900)
                val = (500 + pa - pb) if pa > pb else (-500 + pa - pb) if pa < pb else 0
                tt[key] = val
                return val

            best_a = -2000
            for ma in la:
                worst_b = 2000
                for mb in lb:
                    if ma == mb:
                        v = solve(a, b, avail & ~PBIT[ma], depth + 1)
                    else:
                        v = solve(ma, mb, avail & ~PBIT[a] & ~PBIT[b], depth + 1)
                    if aborted:
                        return 0
                    if v < worst_b:
                        worst_b = v
                    if worst_b <= best_a:
                        break
                if worst_b > best_a:
                    best_a = worst_b
            tt[key] = best_a
            return best_a

        iter_best_dir: Direction | None = None
        iter_best_val = -2000
        for d, mv in root_moves:
            worst = 2000
            for opp in opp_cells:
                opp_moves = legal(opp, me, open_mask)
                if not opp_moves:
                    worst = min(worst, 1000)
                    continue
                for om in opp_moves:
                    if mv == om:
                        val = solve(me, opp, open_mask & ~PBIT[mv], 1)
                    else:
                        val = solve(mv, om, open_mask & ~PBIT[me] & ~PBIT[opp], 1)
                    if aborted:
                        break
                    if val < worst:
                        worst = val
                    if worst <= iter_best_val:
                        break
                if aborted or worst <= iter_best_val:
                    break
            if aborted:
                break
            if worst > iter_best_val:
                iter_best_val = worst
                iter_best_dir = d

        if aborted:
            break
        if iter_best_dir is not None:
            best_completed_dir = iter_best_dir
        if iter_best_val >= 900 or iter_best_val <= -900:
            break

    return best_completed_dir


# ------------------------------------------------------ Evaluation (Root & Fast)
def evaluate_pair(
    me: int,
    opp_cells: tuple[int, ...],
    hard_blocked: list[bool],
    safe_blocked: list[bool],
    cell_credit: list[float],
    opp_is_exact: bool,
    cent_active: bool = True,
    pre_do_list: list[list[int]] | None = None,
    detailed: bool = True,
    opp_weights: tuple[float, ...] | None = None,
) -> float:
    """Evaluate position `me` against `opp_cells` on a unified space scale."""
    ex = count_exits(me, hard_blocked)
    if ex == 0:
        return -500.0

    dm = bfs_dist((me,), hard_blocked)
    exp_space = 0.0
    reach_cnt = 0
    for c in range(SIZE):
        if dm[c] >= 0:
            reach_cnt += 1
            exp_space += cell_credit[c]

    safe_space, frontier = safe_pocket_and_frontier(me, safe_blocked, hard_blocked)
    connected = any(dm[o] >= 0 for o in opp_cells)

    split_loss = 0
    ex_eff = ex
    if ex >= 2:
        # Fast O(V+E) check if `me` splits the graph into multiple components
        hard_blocked[me] = True
        first_nb = -1
        for nb in NBRS_IDX[me]:
            if not hard_blocked[nb]:
                first_nb = nb
                break
        first_sz = bfs_count(first_nb, hard_blocked) if first_nb >= 0 else 0
        if first_sz < reach_cnt - 1:
            best_dm: list[int] | None = None
            best_exp = -1.0
            best_sz = 0
            best_nb = first_nb
            seen_in_split = [False] * SIZE
            for nb in NBRS_IDX[me]:
                if not hard_blocked[nb] and not seen_in_split[nb]:
                    sub_dm = bfs_dist((nb,), hard_blocked)
                    sub_exp = 0.0
                    sub_sz = 0
                    for c in range(SIZE):
                        if sub_dm[c] >= 0:
                            seen_in_split[c] = True
                            sub_sz += 1
                            sub_exp += cell_credit[c]
                    if sub_exp > best_exp or (sub_exp == best_exp and sub_sz > best_sz):
                        best_exp = sub_exp
                        best_sz = sub_sz
                        best_nb = nb
                        best_dm = sub_dm
            split_loss = max(0, (reach_cnt - 1) - best_sz)
            if best_dm is not None:
                dm = [d + 1 if d >= 0 else -1 for d in best_dm]
                dm[me] = 0
                reach_cnt = 1 + best_sz
                exp_space = cell_credit[me] + best_exp
                was_sme = safe_blocked[me]
                safe_blocked[me] = True
                sf_sub, frontier = safe_pocket_and_frontier(best_nb, safe_blocked, hard_blocked)
                safe_blocked[me] = was_sme
                safe_space = (0 if was_sme else 1) + sf_sub
                connected = any(dm[o] >= 0 for o in opp_cells)
                ex_eff = sum(1 for nb in NBRS_IDX[me] if not hard_blocked[nb] and best_dm[nb] >= 0)
        hard_blocked[me] = False

    if pre_do_list is not None:
        do_list = pre_do_list
    else:
        do_list = [bfs_dist((o,), hard_blocked) for o in opp_cells]

    vor_sum = 0.0
    w_tot = 0.0
    for idx_o, do in enumerate(do_list):
        w = opp_weights[idx_o] if (opp_weights is not None and idx_o < len(opp_weights)) else 1.0
        mine = 0.0
        theirs = 0.0
        for c in range(SIZE):
            d_m = dm[c]
            d_o = do[c]
            if d_m >= 0 and (d_o < 0 or d_m < d_o):
                mine += cell_credit[c]
            elif d_o >= 0 and (d_m < 0 or d_o < d_m):
                theirs += cell_credit[c]
        vor_sum += w * (mine - theirs)
        w_tot += w
    vor = vor_sum / (w_tot if w_tot > 0.0 else 1.0)

    if not connected:
        w_vor = W_VOR_VIS if opp_is_exact else 0.30
        score = (
            W_SAFE_SPACE * safe_space
            + W_EXP_SPACE * exp_space
            + w_vor * vor
            - W_SPLIT_PEN * split_loss
        )
        if detailed and reach_cnt <= 36:
            lp_hard, _ = bb_longest_path(me, mask_from_blocked(hard_blocked), node_budget=1800)
            if safe_space < reach_cnt:
                lp_safe, _ = bb_longest_path(me, mask_from_blocked(safe_blocked), node_budget=1200)
                lp = 0.65 * lp_safe + 0.35 * lp_hard
            else:
                lp = float(lp_hard)
            score += 0.38 * lp
        elif split_loss == 0:
            score -= 0.22 * ex_eff
        if safe_space < 5 and frontier <= 1:
            score -= (5 - safe_space) * 2.5
        if opp_is_exact and count_exits(opp_cells[0], hard_blocked) == 0:
            score += 350.0
        return score

    w_vor = W_VOR_VIS if (opp_is_exact or len(opp_cells) <= 4) else W_VOR_HID
    w_cent = W_CENT_ACTIVE if cent_active else 0.14
    score = (
        W_SAFE_SPACE * safe_space
        + W_EXP_SPACE * exp_space
        + w_vor * vor
        - W_SPLIT_PEN * split_loss
        + W_MOB * min(ex_eff, 5)
        - w_cent * CHEB[me][CENTRE_IDX]
    )

    if ex_eff == 1:
        score -= 3.2
    if safe_space < 6 and frontier <= 1:
        score -= (6 - safe_space) * 2.6
    if opp_is_exact and count_exits(opp_cells[0], hard_blocked) == 0:
        score += 350.0
    return score


def bb_eval_fast(
    me: int,
    opp: int,
    open_mask: int,
    cent_active: bool,
    safe_mask: int = 0,
) -> float:
    """Ultra-fast 121-bit bitboard evaluation for minimax leaves and MCTS rollouts."""
    ex_m = (PNBR_MASK[me] & open_mask).bit_count()
    if ex_m == 0:
        return -500.0
    ex_o = (PNBR_MASK[opp] & open_mask).bit_count()
    if ex_o == 0:
        return 450.0

    # Handle post-move articulation split on `me`
    avail_ex_me = open_mask & ~PBIT[me]
    split_loss = 0
    eval_mask = open_mask
    if ex_m >= 2:
        adj_mask = PNBR_MASK[me] & avail_ex_me
        lsb0 = adj_mask & -adj_mask
        nb0 = PAD_TO_IDX[lsb0.bit_length() - 1]
        # Fast O(1) filter: if all neighbors connect directly to nb0, no split is possible
        if (PNBR_MASK[nb0] & adj_mask) != (adj_mask ^ lsb0):
            _, _, split_loss = tarjan_cut_info(me, open_mask)
            if split_loss > 0:
                adj_nbs = [nb for nb in NBRS_IDX[me] if avail_ex_me & PBIT[nb]]
                best_comp = 0
                best_cnt = -1
                for nb in adj_nbs:
                    comp = bb_reach(PBIT[nb], avail_ex_me)
                    cnt = comp.bit_count()
                    if cnt > best_cnt:
                        best_cnt = cnt
                        best_comp = comp
                eval_mask = best_comp | PBIT[me] | (open_mask & ~bb_reach(PBIT[me], open_mask))

    my_vor, opp_vor, my_sp, opp_sp, connected = bb_voronoi_counts(me, opp, eval_mask)
    if not connected:
        lp_m = my_sp
        lp_o = opp_sp
        if my_sp <= 20 and opp_sp <= 20:
            lp_m, _ = bb_longest_path(me, eval_mask, node_budget=350)
            lp_o, _ = bb_longest_path(opp, eval_mask, node_budget=350)
        return 1.0 * (lp_m - lp_o) + 0.35 * (my_sp - opp_sp) - W_SPLIT_PEN * split_loss

    unverified_pen = 0.0
    blind_pen = 0.0
    if safe_mask and safe_mask != open_mask:
        s_mask = safe_mask & eval_mask
        if s_mask & PBIT[me]:
            s_comp = bb_reach(PBIT[me], s_mask)
            safe_sp = s_comp.bit_count()
            frontier = (bb_dilate(s_comp, eval_mask) & ~s_mask).bit_count()
            unverified_pen = 0.16 * max(0, my_sp - safe_sp)
            if safe_sp < 6 and frontier <= 1:
                blind_pen = (6 - safe_sp) * 2.6

    w_cent = W_CENT_ACTIVE if cent_active else 0.14
    score = (
        1.02 * my_sp
        + W_VOR_VIS * (my_vor - opp_vor)
        - W_SPLIT_PEN * split_loss
        + W_MOB * min(ex_m, 5)
        - w_cent * CHEB[me][CENTRE_IDX]
        - unverified_pen
        - blind_pen
    )
    if ex_m == 1:
        score -= 3.2
    return score


# ----------------------------------------------------------- Bomb Decision Logic
def try_kill_bomb(state: TurnState, ms: dict[str, Any], hard_blocked: list[bool]) -> int | None:
    """Place bomb if opponent provably dies in 3x3 blast and we escape adversarially."""
    if not state.has_bomb or state.placed is not None or state.opp is None:
        return None
    me = rc_to_idx(*state.pos)
    opp = rc_to_idx(*state.opp)
    if CHEB[me][opp] > 3:
        return None

    zset = ZONE_SET[me]
    opp_nbrs = [nb for nb in NBRS_IDX[opp] if not hard_blocked[nb] and nb != me] or [opp]

    was_me = hard_blocked[me]
    hard_blocked[me] = True
    try:
        do = bfs_dist((opp,), hard_blocked)
        outside_dists = [do[c] for c in range(SIZE) if do[c] >= 0 and c not in zset]
        min_out = min(outside_dists) if outside_dists else None

        for cd in (2, 3, 4, 5):
            if min_out is not None and min_out <= cd + 1:
                continue
            can_escape_all = True
            for o in opp_nbrs:
                if o == opp:
                    ok = find_escape_path(me, cd, hard_blocked, me, zset) is not None
                else:
                    was_o = hard_blocked[o]
                    hard_blocked[o] = True
                    ok = _adversarial_escape_exists(me, o, cd, hard_blocked, me, zset, node_limit=600)
                    hard_blocked[o] = was_o
                if not ok:
                    can_escape_all = False
                    break
            if can_escape_all:
                return cd
    finally:
        hard_blocked[me] = was_me
    return None


def try_breakout_bomb(
    state: TurnState,
    ms: dict[str, Any],
    hard_blocked: list[bool],
    cell_credit: list[float],
    best_raw_space: int,
    best_safe_space: int,
    best_frontier: int,
    force_race_check: bool = False,
) -> int | None:
    """Place a tactical breakout bomb if genuinely cramped/losing race & adversarially safe."""
    if not state.has_bomb or state.placed is not None:
        return None

    if not force_race_check:
        if best_raw_space > 10 and not (best_safe_space <= 5 and best_frontier <= 1 and best_raw_space <= 13):
            return None

    me = rc_to_idx(*state.pos)
    zset = ZONE_SET[me]

    post_blocked = [False] * SIZE
    for i in ms["obstacles"]:
        post_blocked[i] = True
    for i in ms["known_trails"]:
        if i not in zset:
            post_blocked[i] = True

    # Identify threatening opponent positions (visible or high-probability belief)
    if state.opp is not None:
        threat_opps = [rc_to_idx(*state.opp)]
    else:
        belief_prob: list[float] = ms["belief_prob"]
        threat_opps = [
            c for c in ms["belief"]
            if CHEB[me][c] <= 7 and belief_prob[c] >= 0.02
        ]
        threat_opps.sort(key=lambda c: (CHEB[me][c], -belief_prob[c]))
        threat_opps = threat_opps[:4]

    was_me = hard_blocked[me]
    hard_blocked[me] = True
    try:
        for cd in (2, 3, 4, 5):
            # Adversarial multi-turn escape verification against threatening opponent positions
            safe_escape = True
            for opp_idx in threat_opps:
                if CHEB[me][opp_idx] > cd + 1:
                    continue
                opp_moves = [nb for nb in NBRS_IDX[opp_idx] if not hard_blocked[nb] and nb != me] or [opp_idx]
                for o in opp_moves:
                    if o == opp_idx:
                        ok = find_escape_path(me, cd, hard_blocked, me, zset) is not None
                    else:
                        was_o = hard_blocked[o]
                        hard_blocked[o] = True
                        ok = _adversarial_escape_exists(me, o, cd, hard_blocked, me, zset, node_limit=550)
                        hard_blocked[o] = was_o
                    if not ok:
                        safe_escape = False
                        break
                if not safe_escape:
                    break
            if not safe_escape:
                continue

            # Evaluate post-blast space weighted by cell_credit (avoiding optimistic unseen cells)
            post_credit = list(cell_credit)
            for zc in zset:
                if zc not in ms["obstacles"]:
                    post_credit[zc] = 1.0

            if state.opp is not None and CHEB[me][threat_opps[0]] <= cd + 2:
                opp_idx = threat_opps[0]
                opp_moves = [nb for nb in NBRS_IDX[opp_idx] if not hard_blocked[nb] and nb != me] or [opp_idx]
                worst_post = 1e9
                for o in opp_moves:
                    if o == opp_idx:
                        path, p_sp = find_best_escape_post_space(
                            me, cd, hard_blocked, me, zset, post_blocked, post_credit
                        )
                    else:
                        was_o = hard_blocked[o]
                        hard_blocked[o] = True
                        path, p_sp = find_best_escape_post_space(
                            me, cd, hard_blocked, me, zset, post_blocked, post_credit
                        )
                        hard_blocked[o] = was_o
                    if path is None:
                        worst_post = 0.0
                        break
                    if p_sp < worst_post:
                        worst_post = p_sp
                post_space = worst_post
            else:
                path, post_space = find_best_escape_post_space(
                    me, cd, hard_blocked, me, zset, post_blocked, post_credit
                )
                if path is None:
                    post_space = 0.0

            if post_space <= 0.0:
                continue

            if force_race_check and post_space >= best_raw_space + 4.0:
                return cd
            if (best_raw_space <= 4 and post_space >= best_raw_space + 2.0) or (
                post_space >= best_raw_space + 8.0
            ):
                return cd
    finally:
        hard_blocked[me] = was_me
    return None


# ------------------------------------- Regime 2: Iterative-Deepening Minimax
def id_simultaneous_minimax(
    me: int,
    opp: int,
    pool: list[tuple[Direction, int]],
    open_mask: int,
    safe_mask: int,
    cent_active: bool,
    deadline: float,
    w_min: float,
) -> tuple[dict[Direction, float], bool]:
    """Iterative-deepening simultaneous alpha-beta minimax over bitboards.

    Returns (action_scores, completed_depth_ge_3).
    """
    opp_moves = [nb for nb in NBRS_IDX[opp] if (open_mask & PBIT[nb]) and nb != me]
    if not opp_moves:
        return {d: 500.0 for d, _ in pool}, True

    # Fast 1-ply ordering for root & inner move sorting
    def order_moves(pos: int, other: int, avail: int, limit: int) -> list[int]:
        cands = [nb for nb in NBRS_IDX[pos] if (avail & PBIT[nb]) and nb != other]
        if len(cands) > 1:
            cands.sort(key=lambda x: ((PNBR_MASK[x] & avail).bit_count(), -CHEB[x][CENTRE_IDX]), reverse=True)
        return cands[:limit]

    scores: dict[Direction, float] = {d: -1e9 for d, _ in pool}
    aborted = False
    nodes = 0
    w_avg = 1.0 - w_min

    # Depth 1 exact full matrix
    root_pairs: list[tuple[Direction, int, float, list[tuple[float, int]]]] = []
    for d, mv in pool:
        vals: list[tuple[float, int]] = []
        for om in opp_moves:
            if om == mv:
                v = bb_eval_fast(me, opp, open_mask & ~PBIT[mv], cent_active, safe_mask)
            else:
                v = bb_eval_fast(mv, om, open_mask & ~PBIT[me] & ~PBIT[opp], cent_active, safe_mask)
            vals.append((v, om))
        raw = [v for v, _ in vals]
        sc1 = w_min * min(raw) + w_avg * (sum(raw) / len(raw))
        scores[d] = sc1
        vals.sort(key=lambda x: x[0])
        root_pairs.append((d, mv, sc1, vals))

    root_pairs.sort(key=lambda x: x[2], reverse=True)
    completed_depth3 = False

    def search_node(cur_m: int, cur_o: int, depth: int, alpha: float, avail: int) -> float:
        nonlocal nodes, aborted
        nodes += 1
        if (nodes & 31) == 0 and time.perf_counter() >= deadline:
            aborted = True
            return 0.0

        lim = 4 if depth >= 2 else 5
        m_list = order_moves(cur_m, cur_o, avail, lim)
        if not m_list:
            return -500.0 - depth
        o_list = order_moves(cur_o, cur_m, avail, lim)
        if not o_list:
            return 450.0 + depth
        if depth <= 0:
            return bb_eval_fast(cur_m, cur_o, avail, cent_active, safe_mask)

        best = -1e9
        cur_alpha = alpha
        for mm in m_list:
            worst = 1e9
            for om in o_list:
                if om == mm:
                    v = search_node(cur_m, cur_o, depth - 1, cur_alpha, avail & ~PBIT[mm])
                else:
                    v = search_node(mm, om, depth - 1, cur_alpha, avail & ~PBIT[cur_m] & ~PBIT[cur_o])
                if aborted:
                    return 0.0
                if v < worst:
                    worst = v
                if worst <= cur_alpha:
                    break
            if worst > best:
                best = worst
            if best > cur_alpha:
                cur_alpha = best
        return best

    for rem_depth in (1, 2, 3):
        if time.perf_counter() >= deadline:
            break
        iter_scores: dict[Direction, float] = {}
        opp_order = order_moves(opp, me, open_mask, 5 if rem_depth <= 2 else 4)
        for d, mv, _, prev_vals in root_pairs:
            ordered_o = [o for _, o in prev_vals if o in opp_order]
            for o in opp_order:
                if o not in ordered_o:
                    ordered_o.append(o)

            opp_vals: list[float] = []
            for om in ordered_o:
                if om == mv:
                    v = search_node(me, opp, rem_depth, -1e9, open_mask & ~PBIT[mv])
                else:
                    v = search_node(mv, om, rem_depth, -1e9, open_mask & ~PBIT[me] & ~PBIT[opp])
                if aborted:
                    break
                opp_vals.append(v)
            if aborted:
                break
            sc = w_min * min(opp_vals) + w_avg * (sum(opp_vals) / len(opp_vals))
            iter_scores[d] = sc

        if aborted or len(iter_scores) < len(pool):
            break
        scores = iter_scores
        if rem_depth >= 2:
            completed_depth3 = True
        root_pairs.sort(key=lambda x: scores[x[0]], reverse=True)

    return scores, completed_depth3


# ----------------------------------------- Regime 3: Simultaneous IS-DUCT MCTS
def _rollout_step_policy(
    pos: int,
    other: int,
    avail: int,
    rng: random.Random,
    target_centre: bool,
) -> int | None:
    """Fast heuristic-guided move choice during MCTS playouts."""
    best_nb: int | None = None
    best_w = -1e9
    for nb in NBRS_IDX[pos]:
        if not (avail & PBIT[nb]) or nb == other:
            continue
        deg = (PNBR_MASK[nb] & avail).bit_count()
        w = float(deg)
        if deg == 0:
            w -= 10.0
        elif deg == 1:
            w -= 2.0
        if target_centre:
            w -= 0.35 * CHEB[nb][CENTRE_IDX]
        w += rng.random() * 0.15
        if w > best_w:
            best_w = w
            best_nb = nb
    return best_nb


def is_duct_mcts(
    me: int,
    pool: list[tuple[Direction, int]],
    particles: list[tuple[int, int, float]],
    cent_active: bool,
    pickup_active: bool,
    deadline: float,
    rng: random.Random,
    prior_scores: dict[Direction, float] | None = None,
    rollout_depth: int = 7,
    max_iters: int = 1600,
) -> dict[Direction, float]:
    """Simultaneous Information-Set Decoupled UCT (IS-DUCT) over bitboard particles.

    `particles` is a list of `(opp_idx, open_mask, weight)` representing sampled
    consistent world states (exact when opponent is visible, belief-sampled in fog).
    """
    if not particles or len(pool) <= 1:
        return {d: 0.0 for d, _ in pool}

    k_cnt = len(pool)
    # Normalize particle weights for weighted sampling
    w_sum = sum(p[2] for p in particles)
    if w_sum <= 0.0:
        cum_w = [(i + 1) / len(particles) for i in range(len(particles))]
    else:
        acc = 0.0
        cum_w = []
        for _, _, pw in particles:
            acc += pw / w_sum
            cum_w.append(acc)

    # Root statistics for our actions (shared across information set)
    n_me = [0] * k_cnt
    v_me = [0.0] * k_cnt

    # Warm-start priors from 1-ply / minimax scores (converted via logistic sigmoid)
    if prior_scores:
        vals = [prior_scores[d] for d, _ in pool]
        mean_v = sum(vals) / len(vals)
        for i, (d, _) in enumerate(pool):
            p_norm = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, (prior_scores[d] - mean_v) / 8.0))))
            n_me[i] = 2
            v_me[i] = 2.0 * p_norm

    # Per-particle decoupled opponent root & ply-1 UCT stats
    opp_root_moves: list[list[int]] = []
    n_opp_root: list[list[int]] = []
    v_opp_root: list[list[float]] = []
    # 2nd-ply decoupled tables per (particle_idx, our_idx, opp_move_idx)
    ply2_me_stats: dict[tuple[int, int, int], tuple[list[int], list[int], list[float]]] = {}

    for opp_idx, omask, _ in particles:
        omvs = [nb for nb in NBRS_IDX[opp_idx] if (omask & PBIT[nb]) and nb != me]
        if not omvs:
            omvs = [opp_idx]
        opp_root_moves.append(omvs)
        n_opp_root.append([0] * len(omvs))
        v_opp_root.append([0.0] * len(omvs))

    total_iters = 0
    c_uct = 0.85

    def ucb_pick(counts: list[int], values: list[float], total_n: int) -> int:
        log_n = math.log(total_n + 1)
        best_i = 0
        best_u = -1e18
        for i, cnt in enumerate(counts):
            if cnt == 0:
                return i
            u = (values[i] / cnt) + c_uct * math.sqrt(log_n / cnt)
            if u > best_u:
                best_u = u
                best_i = i
        return best_i

    while total_iters < max_iters:
        if (total_iters & 31) == 0 and time.perf_counter() >= deadline:
            break
        total_iters += 1

        # Sample a particle consistent with our information set
        if len(particles) == 1:
            p_idx = 0
        else:
            r = rng.random()
            p_idx = len(particles) - 1
            for idx, cw in enumerate(cum_w):
                if r <= cw:
                    p_idx = idx
                    break

        opp0, avail, _ = particles[p_idx]
        omvs = opp_root_moves[p_idx]

        # Root decoupled UCT selection
        tot_me = sum(n_me)
        i_me = ucb_pick(n_me, v_me, tot_me)
        tot_opp = sum(n_opp_root[p_idx])
        i_opp = ucb_pick(n_opp_root[p_idx], v_opp_root[p_idx], tot_opp)

        mv1 = pool[i_me][1]
        om1 = omvs[i_opp]

        if om1 == mv1:
            cur_m, cur_o = me, opp0
            avail = avail & ~PBIT[mv1]
        else:
            cur_m, cur_o = mv1, om1
            avail = avail & ~PBIT[me] & ~PBIT[opp0]

        # Ply-2 decoupled UCT selection inside tree (if not terminal)
        key2 = (p_idx, i_me, i_opp)
        p2_entry = ply2_me_stats.get(key2)
        if p2_entry is None:
            m2_cands = [nb for nb in NBRS_IDX[cur_m] if (avail & PBIT[nb]) and nb != cur_o]
            p2_entry = (m2_cands, [0] * len(m2_cands), [0.0] * len(m2_cands))
            ply2_me_stats[key2] = p2_entry

        m2_cands, n2_me, v2_me = p2_entry
        i2_me = -1
        term_val: float | None = None

        if not m2_cands:
            term_val = 0.0
        else:
            o2_cands = [nb for nb in NBRS_IDX[cur_o] if (avail & PBIT[nb]) and nb != cur_m]
            if not o2_cands:
                term_val = 1.0
            else:
                i2_me = ucb_pick(n2_me, v2_me, sum(n2_me))
                mv2 = m2_cands[i2_me]
                om2 = _rollout_step_policy(cur_o, cur_m, avail, rng, pickup_active)
                if om2 is None:
                    term_val = 1.0
                elif mv2 == om2:
                    avail &= ~PBIT[mv2]
                else:
                    avail &= ~(PBIT[cur_m] | PBIT[cur_o])
                    cur_m, cur_o = mv2, om2

                # Guided bitboard playout for remaining rollout_depth plies
                if term_val is None:
                    for step_r in range(rollout_depth):
                        nm = _rollout_step_policy(cur_m, cur_o, avail, rng, pickup_active)
                        no = _rollout_step_policy(cur_o, cur_m, avail, rng, pickup_active)
                        if nm is None and no is None:
                            term_val = 0.5
                            break
                        if nm is None:
                            term_val = 0.02 + 0.005 * step_r
                            break
                        if no is None:
                            term_val = 0.98 - 0.005 * step_r
                            break
                        if nm == no:
                            avail &= ~PBIT[nm]
                        else:
                            avail &= ~(PBIT[cur_m] | PBIT[cur_o])
                            cur_m, cur_o = nm, no

        if term_val is None:
            raw_eval = bb_eval_fast(cur_m, cur_o, avail, cent_active)
            # Smoothly map heuristic score to [0.05, 0.95] win probability
            term_val = 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, raw_eval / 14.0))))

        # Backpropagate decoupled rewards (zero-sum)
        n_me[i_me] += 1
        v_me[i_me] += term_val
        n_opp_root[p_idx][i_opp] += 1
        v_opp_root[p_idx][i_opp] += 1.0 - term_val
        if i2_me >= 0:
            n2_me[i2_me] += 1
            v2_me[i2_me] += term_val

    # Return expected win value per root move (normalized to evaluation scale)
    out: dict[Direction, float] = {}
    for i, (d, _) in enumerate(pool):
        mean_q = v_me[i] / n_me[i] if n_me[i] > 0 else 0.5
        out[d] = mean_q
    return out


def _sample_particles(
    me: int,
    state: TurnState,
    ms: dict[str, Any],
    hard_blocked: list[bool],
    num_particles: int = 16,
) -> list[tuple[int, int, float]]:
    """Build weighted `(opp_idx, open_mask, weight)` particles consistent with belief."""
    base_mask = mask_from_blocked(hard_blocked)
    if state.opp is not None:
        return [(rc_to_idx(*state.opp), base_mask, 1.0)]

    belief: set[int] = ms["belief"]
    belief_prob: list[float] = ms["belief_prob"]
    opp_touched: list[int] = ms["opp_touched"]
    last_seen: list[int] = ms["last_seen"]
    opp_visit_risk: list[float] = ms["opp_visit_risk"]
    rng: random.Random = ms["rng"]

    cands = sorted(belief, key=lambda c: belief_prob[c], reverse=True)
    if not cands:
        return []

    # High-risk unseen cells that could contain an opponent trail
    risky_cells = [
        c for c in range(SIZE)
        if (base_mask & PBIT[c]) and c != me and c not in VISION_SET[me] and opp_touched[c] >= last_seen[c]
    ]

    particles: list[tuple[int, int, float]] = []
    top_k = min(num_particles, len(cands))
    if len(cands) <= num_particles:
        chosen = list(cands)
        # Replicate top particles up to num_particles for better trail sampling diversity
        while len(chosen) < num_particles:
            chosen.append(cands[len(chosen) % len(cands)])
    else:
        chosen = cands[:num_particles]

    for idx_p, opp_c in enumerate(chosen):
        pmask = base_mask
        # For particles beyond the first, sample unseen trails proportional to opp_visit_risk
        if idx_p >= 2 and risky_cells:
            for rc in risky_cells:
                if rc == opp_c:
                    continue
                p_trail = min(0.55, 0.12 + 0.55 * opp_visit_risk[rc])
                if rng.random() < p_trail:
                    pmask &= ~PBIT[rc]
        # Keep opponent connected to at least 1 neighbor if possible
        if (PNBR_MASK[opp_c] & pmask) == 0:
            pmask = base_mask
        particles.append((opp_c, pmask, max(1e-4, belief_prob[opp_c])))
    return particles


# ------------------------------------------------------------ Main Decision Hook
def choose(state: TurnState, ms: dict[str, Any], tournament_state: dict[str, Any]) -> Action:
    t0 = time.perf_counter()
    rng: random.Random = ms["rng"]
    b = state.board
    me = rc_to_idx(*state.pos)

    hard_blocked, safe_blocked, cell_credit = sync_memory(state, ms, tournament_state)
    bomb_idx = rc_to_idx(*state.placed.pos) if state.placed is not None else None

    # Compute legal moves excluding placed-bomb square BEFORE any search
    legal_all = b.legal_moves()
    fallback_dirs = [
        d for d in legal_all
        if (c := b.simulate_move(d)) is not None and rc_to_idx(*c) != bomb_idx
    ]
    fallback_action = move(fallback_dirs[0] if fallback_dirs else "N")

    cands: list[tuple[Direction, int]] = []
    for d in fallback_dirs:
        cell = b.simulate_move(d)
        if cell is None:
            continue
        c_idx = rc_to_idx(*cell)
        if c_idx == bomb_idx:
            continue
        cands.append((d, c_idx))

    if not cands:
        ms["intended_move"] = None
        return fallback_action

    # 1. Provable kill bomb (adversarial multi-turn escape verified)
    kill_cd = try_kill_bomb(state, ms, hard_blocked)
    if kill_cd is not None:
        ms["my_bomb_pos"] = me
        ms["my_cd"] = kill_cd
        ms["intended_move"] = me
        return place_bomb(kill_cd)

    # 2. Active bomb safety filtering
    pool, use_post_blast = filter_bomb_candidates(cands, state, ms, hard_blocked)

    eval_hard = hard_blocked
    eval_safe = safe_blocked
    eval_credit = cell_credit
    if use_post_blast and bomb_idx is not None:
        zset = ZONE_SET[bomb_idx]
        eval_hard = list(hard_blocked)
        eval_safe = list(safe_blocked)
        eval_credit = list(cell_credit)
        for zc in zset:
            if zc not in ms["obstacles"]:
                eval_hard[zc] = False
                eval_safe[zc] = False
                eval_credit[zc] = 1.0

    # Parse deadline_ms safely (supports remaining ms or Unix epoch ms)
    if state.deadline_ms > 1_000_000_000_000:
        rem_ms = max(0.0, state.deadline_ms - time.time() * 1000.0)
    elif state.deadline_ms > 0:
        rem_ms = float(state.deadline_ms)
    else:
        rem_ms = float(ms.get("turn_timeout_ms", 3000))

    # Adaptive per-turn budget: fast on forced/simple turns, deeper on contested fog/tactical turns
    opp_visible = state.opp is not None
    if len(pool) <= 1:
        budget_s = 0.005
    elif opp_visible:
        budget_s = min(0.14, max(0.02, (rem_ms - 180.0) / 1000.0 * 0.25))
    else:
        budget_s = min(0.16, max(0.02, (rem_ms - 180.0) / 1000.0 * 0.28))
    hard_stop = t0 + budget_s

    opp_cells = (rc_to_idx(*state.opp),) if opp_visible else tuple(ms["belief"])
    cent_active = state.pickup or (state.t <= 12 and not ms["bomb_ever_appeared"] and not ms["pickup_destroyed"])

    # 3. Exact small-component endgame solver (when localized & no active/held bomb)
    exact_opponents = (
        (rc_to_idx(*state.opp),) if opp_visible
        else tuple(ms["belief"]) if len(ms["belief"]) <= 2
        else ()
    )
    if exact_opponents and state.placed is None and not state.has_bomb:
        exact = exact_small_endgame(
            me, exact_opponents, eval_hard,
            min(hard_stop, t0 + 0.07),
        )
        if exact is not None and any(d == exact for d, _ in pool):
            ms["intended_move"] = rc_to_idx(*b.simulate_move(exact))
            return move(exact)

    # 4. Compute pocket stats & check breakout bomb (including disconnected losing race)
    eval_hard[me] = True
    eval_safe[me] = True
    best_raw = 0
    best_safe = 0
    best_front = 0
    for _, m in pool:
        raw_sp = bfs_count(m, eval_hard)
        sf_sp, fr = safe_pocket_and_frontier(m, eval_safe, eval_hard)
        if raw_sp > best_raw:
            best_raw = raw_sp
            best_safe = sf_sp
            best_front = fr
    eval_hard[me] = False
    eval_safe[me] = False

    # Check connectivity on current eval_hard
    dm_conn = bfs_dist((me,), eval_hard)
    is_connected = any(dm_conn[o] >= 0 for o in opp_cells)

    if state.has_bomb and state.placed is None:
        losing_race = False
        if not is_connected and opp_visible:
            opp_idx = rc_to_idx(*state.opp)
            opp_sp = bfs_count(opp_idx, eval_hard)
            if best_raw + 2 < opp_sp:
                losing_race = True
        brk_cd = try_breakout_bomb(
            state, ms, hard_blocked, cell_credit,
            best_raw, best_safe, best_front,
            force_race_check=losing_race,
        )
        if brk_cd is not None:
            ms["my_bomb_pos"] = me
            ms["my_cd"] = brk_cd
            ms["intended_move"] = me
            return place_bomb(brk_cd)

    # Forced single move after bomb filtering
    if len(pool) == 1:
        ms["intended_move"] = pool[0][1]
        return move(pool[0][0])

    # 5. Regime-based evaluation & search
    scored: list[tuple[Direction, int, float]] = []
    open_mask = mask_from_blocked(eval_hard)

    if not is_connected:
        # REGIME 1: Disconnected Endgame — 121-bit Longest-Path Solver + Safe/Hard Blend
        was_hme = eval_hard[me]
        was_sme = eval_safe[me]
        eval_hard[me] = True
        eval_safe[me] = True
        open_ex_me = mask_from_blocked(eval_hard)
        safe_ex_me = mask_from_blocked(eval_safe)
        try:
            reps = opp_cells if len(opp_cells) <= 4 else tuple(choose_rep_opps(ms["belief_prob"], ms["belief"], me))
            pre_do = [bfs_dist((o,), eval_hard) for o in reps]
            for d, m in pool:
                base_val = evaluate_pair(
                    m, reps, eval_hard, eval_safe, eval_credit,
                    opp_is_exact=opp_visible, cent_active=False,
                    pre_do_list=pre_do, detailed=False,
                )
                # Deep bitboard longest-path solver across ALL component sizes
                lp_h, _ = bb_longest_path(m, open_ex_me, node_budget=4500, deadline=hard_stop)
                if safe_ex_me != open_ex_me:
                    lp_s, _ = bb_longest_path(m, safe_ex_me, node_budget=2500, deadline=hard_stop)
                    lp_blend = 0.65 * lp_s + 0.35 * lp_h
                else:
                    lp_blend = float(lp_h)
                scored.append((d, m, base_val + 1.15 * lp_blend))
        finally:
            eval_hard[me] = was_hme
            eval_safe[me] = was_sme

    elif opp_visible:
        # REGIME 2: Contested & Visible — Detailed Ply-1 Anchor + ID Simultaneous Minimax + MCTS
        opp = rc_to_idx(*state.opp)
        opp_moves = [nb for nb in NBRS_IDX[opp] if not eval_hard[nb] and nb != me] or [opp]
        w_min = 0.80 if CHEB[me][opp] <= 2 else 0.70
        w_avg = 1.0 - w_min

        # Exact ply-1 evaluation preserving cell_credit and safe_pocket_and_frontier
        ply1_scores: dict[Direction, float] = {}
        for d, m in pool:
            raw_vals: list[float] = []
            for o in opp_moves:
                if o == m:
                    w_m, ws_m = eval_hard[m], eval_safe[m]
                    eval_hard[m] = eval_safe[m] = True
                    v = evaluate_pair(
                        me, (opp,), eval_hard, eval_safe, eval_credit,
                        opp_is_exact=True, cent_active=cent_active, detailed=True,
                    )
                    eval_hard[m], eval_safe[m] = w_m, ws_m
                else:
                    w_me, w_o = eval_hard[me], eval_hard[opp]
                    ws_me, ws_o = eval_safe[me], eval_safe[opp]
                    eval_hard[me] = eval_hard[opp] = True
                    eval_safe[me] = eval_safe[opp] = True
                    v = evaluate_pair(
                        m, (o,), eval_hard, eval_safe, eval_credit,
                        opp_is_exact=True, cent_active=cent_active, detailed=True,
                    )
                    eval_hard[me], eval_hard[opp] = w_me, w_o
                    eval_safe[me], eval_safe[opp] = ws_me, ws_o
                raw_vals.append(v)
            ply1_scores[d] = w_min * min(raw_vals) + w_avg * (sum(raw_vals) / len(raw_vals))

        safe_mask = mask_from_blocked(eval_safe)
        mm_deadline = min(hard_stop, t0 + budget_s * 0.75)
        mm_scores, _ = id_simultaneous_minimax(
            me, opp, pool, open_mask, safe_mask, cent_active, mm_deadline, w_min
        )

        mcts_vals: dict[Direction, float] | None = None
        if time.perf_counter() + 0.012 < hard_stop and best_raw > 14:
            mcts_vals = is_duct_mcts(
                me, pool, [(opp, open_mask, 1.0)],
                cent_active, state.pickup, hard_stop, rng,
                prior_scores=mm_scores, rollout_depth=6, max_iters=600,
            )

        for d, m in pool:
            val = 0.30 * ply1_scores[d] + 0.70 * mm_scores[d]
            if mcts_vals is not None:
                val += 6.0 * (mcts_vals[d] - 0.5)
            scored.append((d, m, val))

    else:
        # REGIME 3: Contested in Fog of War — 1-Ply Bayesian Baseline + IS-DUCT MCTS
        static_bl = [False] * SIZE
        for i in ms["obstacles"]:
            static_bl[i] = True
        for i in ms["known_trails"]:
            static_bl[i] = True
        nxt_opp = expand_belief(set(ms["belief"]), static_bl, 1)
        nxt_opp.discard(me)
        if state.placed is not None:
            nxt_opp.discard(rc_to_idx(*state.placed.pos))
        if not nxt_opp:
            nxt_opp = set(ms["belief"]) or {CENTRE_IDX}

        # Propagate next-turn belief probabilities for weighted Voronoi
        nxt_prob = _propagate_belief_prob(
            ms["belief_prob"], static_bl, 1,
            state.pickup, (state.t <= 12 and not ms["bomb_ever_appeared"]), 0.5,
        )
        reps = list(nxt_opp) if len(nxt_opp) <= 4 else choose_rep_opps(nxt_prob, nxt_opp, me)
        rep_weights = tuple(max(1e-4, nxt_prob[r]) for r in reps)

        was_me = eval_hard[me]
        was_sme = eval_safe[me]
        eval_hard[me] = True
        eval_safe[me] = True
        base_scores: dict[Direction, float] = {}
        try:
            pre_do = [bfs_dist((o,), eval_hard) for o in reps]
            for d, m in pool:
                base_scores[d] = evaluate_pair(
                    m, tuple(reps), eval_hard, eval_safe, eval_credit,
                    opp_is_exact=False, cent_active=cent_active,
                    pre_do_list=pre_do, detailed=True, opp_weights=rep_weights,
                )
        finally:
            eval_hard[me] = was_me
            eval_safe[me] = was_sme

        # Sample belief-consistent particles & run Simultaneous IS-DUCT MCTS
        particles = _sample_particles(me, state, ms, eval_hard, num_particles=14)
        mcts_vals = is_duct_mcts(
            me, pool, particles,
            cent_active, state.pickup, hard_stop, rng,
            prior_scores=base_scores, rollout_depth=7, max_iters=1100,
        )

        for d, m in pool:
            val = base_scores[d] + 8.0 * (mcts_vals[d] - 0.5)
            scored.append((d, m, val))

    # 6. Bomb pickup routing bonus
    pickup_open = state.pickup and not state.has_bomb and state.placed is None
    if pickup_open:
        dm_now = bfs_dist((me,), eval_hard)
        my_dist_c = dm_now[CENTRE_IDX]
        if my_dist_c >= 0:
            do_now = bfs_dist(opp_cells, eval_hard)
            opp_dist_c = do_now[CENTRE_IDX]
            was_hme = eval_hard[me]
            was_sme = eval_safe[me]
            eval_hard[me] = True
            eval_safe[me] = True
            try:
                for i, (d, m, val) in enumerate(scored):
                    if m == CENTRE_IDX:
                        sf_c = bfs_count(CENTRE_IDX, eval_safe)
                        if sf_c >= 5:
                            bonus = 6.5 if (opp_dist_c < 0 or opp_dist_c > 1) else 2.2
                            scored[i] = (d, m, val + bonus)
                    elif opp_dist_c < 0 or my_dist_c <= opp_dist_c + 1:
                        dm_m = bfs_dist((m,), eval_hard)
                        d_after = dm_m[CENTRE_IDX]
                        if d_after >= 0:
                            scored[i] = (d, m, val + 1.25 * (my_dist_c - d_after))
            finally:
                eval_hard[me] = was_hme
                eval_safe[me] = was_sme

    best_val = -1e18
    best_move: tuple[Direction, int] = pool[0]
    for d, m, val in scored:
        v = val + rng.random() * 1e-4
        if v > best_val:
            best_val = v
            best_move = (d, m)

    ms["intended_move"] = best_move[1]
    return move(best_move[0])


def on_turn(
    state: TurnState,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> Action:
    try:
        return choose(state, match_state, tournament_state)
    except Exception:  # never crash: fall back to any legal move avoiding bomb square
        try:
            legal = state.board.legal_moves()
            if state.placed is not None:
                bp = tuple(state.placed.pos)
                legal = [d for d in legal if state.board.simulate_move(d) != bp]
            if legal:
                return move(random.choice(legal))
        except Exception:
            pass
        return move("N")


def on_match_end(
    end: EndInfo,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> None:
    tournament_state["matches"] += 1
    if end.is_draw:
        tournament_state["draws"] += 1
    elif end.is_win:
        tournament_state["wins"] += 1
    else:
        tournament_state["losses"] += 1
    if isinstance(match_state, dict) and not match_state.get("opp_pickup_recorded"):
        # If match ended and opponent never picked up bomb even though pickup appeared
        if match_state.get("bomb_ever_appeared") and not match_state.get("opp_has_bomb") and not match_state.get("opp_bomb_seen"):
            tournament_state["opp_pickup_trials"] = tournament_state.get("opp_pickup_trials", 0) + 1


if __name__ == "__main__":
    run_agent(setup_match, on_turn, on_match_end, tournament_state)
