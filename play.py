"""AgentWars Isolation Arena bot.

Strategy:
  1. Strict SDK compliance & legality guarantees with safe fallback.
  2. Exact fog-of-war memory: tracks cell freshness, possible opponent trails,
     bomb-cleared zones, bomb pickup inference, and opponent bomb ownership.
  3. Dual flood-fill evaluation: confirmed safe space + uncertainty-weighted
     reachable space, blind-alley detection (tiny safe pocket with <=1 frontier
     exit), and post-move articulation check.
  4. Two-phase evaluation on a unified space scale:
     - Contested phase: Voronoi territory, positive mobility, 2-ply simultaneous
       minimax-mixed search when opponent is visible.
     - Disconnected endgame phase: unified Voronoi/space + bounded longest-path
       DFS + Warnsdorff component-preserving tie-breaking.
  5. Bomb strategy: safe pickup routing, provable kill traps (adversarial
     escape check), tactical breakout bombs when genuinely cramped, and safe
     blast evasion.
"""

from __future__ import annotations

import random
import time
from collections import deque
from functools import lru_cache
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
from client.types import DIR_DELTAS, Direction

N = 9
SIZE = N * N
CENTRE = (4, 4)
CENTRE_IDX = 4 * N + 4

NBRS_IDX: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        (r + dr) * N + (c + dc)
        for dr, dc in DIR_DELTAS.values()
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

# Evaluation weights (unified scale across connected & disconnected phases)
W_SAFE_SPACE = 0.10     # Tie-breaker toward verified cells (blind-alley guard handles traps)
W_EXP_SPACE = 0.95      # Uncertainty-weighted reachable space (primary survival signal)
W_SPLIT_PEN = 0.25      # Tie-break penalty for stranding cells after scoring post-split space
W_VOR_VIS = 0.50        # Voronoi diff when opponent is visible / tightly localized
W_VOR_HID = 0.24        # Representative Voronoi diff when opponent is hidden
W_MOB = 0.42            # Positive mobility (more exits = harder to cut off)
W_CENT = 0.25           # Contested-phase centralization to control center & bomb spawn

tournament_state: dict[str, Any] = {"matches": 0, "wins": 0, "draws": 0, "losses": 0}


def rc_to_idx(r: int, c: int) -> int:
    return r * N + c


def _search_deadline(state: TurnState, started: float) -> float:
    """Translate either SDK deadline convention to a monotonic stop time."""
    local_cap = started + 2.15
    raw = getattr(state, "deadline_ms", 0)
    if not raw:
        return local_cap
    now_wall = time.time()
    # Unix milliseconds are currently large; smaller values represent remaining ms.
    remaining = (raw / 1000.0 - now_wall) if raw > 100_000_000_000 else raw / 1000.0
    return min(local_cap, time.perf_counter() + max(0.0, remaining - 0.15))


# Reusable scratch buffers for zero-allocation BFS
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
                # Unverified cell directly bordering our confirmed safe pocket
                _BFS_STAMP[nb] = sid
                frontier += 1
    return safe_cnt, frontier


def count_exits(cell: int, blocked: list[bool]) -> int:
    return sum(1 for nb in NBRS_IDX[cell] if not blocked[nb])


def expand_belief(belief: set[int], blocked: list[bool], steps: int) -> set[int]:
    for _ in range(max(0, steps)):
        nb_set: set[int] = set(belief)
        for c in belief:
            for nb in NBRS_IDX[c]:
                if not blocked[nb]:
                    nb_set.add(nb)
        belief = nb_set
    return belief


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


def find_best_escape_post_space(
    start: int,
    steps: int,
    blocked: list[bool],
    bomb_idx: int,
    zset: frozenset[int],
    post_blocked: list[bool],
) -> tuple[list[int] | None, int]:
    """Find an escape path of `steps` moves maximizing post-blast reachable space."""
    if steps <= 0:
        if start not in zset:
            return [], bfs_count(start, post_blocked)
        return None, 0

    visited = [False] * SIZE
    visited[start] = True
    cur_path: list[int] = []
    best_path: list[int] | None = None
    best_score = -1
    nodes = 0
    node_limit = 500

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
                sp = bfs_count(cur, post_blocked)
                for p in added:
                    post_blocked[p] = False
                if sp > best_score:
                    best_score = sp
                    best_path = list(cur_path)
            return
        for nb in NBRS_IDX[cur]:
            if visited[nb] or blocked[nb] or nb == bomb_idx:
                continue
            if left == 1 and nb in zset:
                continue
            visited[nb] = True
            cur_path.append(nb)
            dfs(nb, left - 1)
            cur_path.pop()
            visited[nb] = False

    dfs(start, steps)
    return best_path, best_score


def longest_path_score(start: int, blocked: list[bool], node_budget: int = 1500) -> int:
    """Bounded DFS with Warnsdorff ordering to estimate survival turns in a component."""
    if blocked[start]:
        return 0
    vis = list(blocked)
    vis[start] = True
    best_depth = 0
    nodes = 0

    def dfs(cur: int, depth: int) -> None:
        nonlocal best_depth, nodes
        if depth > best_depth:
            best_depth = depth
        if nodes >= node_budget:
            return
        nodes += 1
        cands: list[tuple[int, int]] = []
        for nb in NBRS_IDX[cur]:
            if not vis[nb]:
                deg = 0
                for nb2 in NBRS_IDX[nb]:
                    if not vis[nb2]:
                        deg += 1
                cands.append((deg, nb))
        if not cands:
            return
        cands.sort()
        for _, nb in cands:
            vis[nb] = True
            dfs(nb, depth + 1)
            vis[nb] = False
            if nodes >= node_budget:
                return

    dfs(start, 1)
    return best_depth


# ---------------------------------------------------------------- match hooks
def setup_match(start: StartInfo, tournament_state: dict[str, Any]) -> dict[str, Any]:
    obs = {rc_to_idx(r, c) for r, c in start.obstacles}
    pos_idx = rc_to_idx(*start.pos)
    opp_idx = rc_to_idx(*start.opp_start)
    opp_touched = [-1] * SIZE
    opp_touched[opp_idx] = 1
    return {
        "match_id": start.match_id,
        "you": start.you,
        "rng": random.Random(),
        "obstacles": obs,
        "known_trails": set(),
        "last_seen": [0] * SIZE,
        "opp_touched": opp_touched,
        "belief": {opp_idx},
        "belief_t": None,
        "last_pos": pos_idx,
        "intended_move": None,
        "my_bomb_pos": None,
        "my_cd": None,
        "opp_bomb_seen": False,
        "opp_has_bomb": False,
        "prev_pickup": False,
        "prev_placed": None,
    }


def sync_memory(state: TurnState, ms: dict[str, Any]) -> tuple[list[bool], list[bool], list[float]]:
    """Synchronize fog-of-war board memory, bomb blasts, and opponent belief."""
    b = state.board
    t = state.t
    me = rc_to_idx(*state.pos)
    obs: set[int] = ms["obstacles"]
    known_trails: set[int] = ms["known_trails"]
    last_seen: list[int] = ms["last_seen"]
    opp_touched: list[int] = ms["opp_touched"]

    # Detect bomb explosion from previous turn (placed -> None)
    prev_placed = ms["prev_placed"]
    if prev_placed is not None and state.placed is None:
        for zc in ZONE_IDX[prev_placed]:
            known_trails.discard(zc)
            if last_seen[zc] < t - 1:
                last_seen[zc] = t - 1

    if state.placed is None:
        ms["my_bomb_pos"] = None
        ms["my_cd"] = None
        ms["prev_placed"] = None
    else:
        ms["prev_placed"] = rc_to_idx(*state.placed.pos)

    # Sync 5x5 vision window trails & freshness
    vis_trails = {rc_to_idx(r, c) for r, c in state.trails}
    for vc in VISION_IDX[me]:
        last_seen[vc] = t
        if vc in vis_trails:
            known_trails.add(vc)
        else:
            known_trails.discard(vc)
    known_trails.update(vis_trails)

    if state.pickup:
        known_trails.discard(CENTRE_IDX)

    # Detect if opponent picked up the bomb at (4,4) last turn
    opp_picked_up_now = False
    if ms["prev_pickup"] and not state.pickup and not state.has_bomb and state.placed is None:
        if ms["intended_move"] != CENTRE_IDX:
            ms["opp_has_bomb"] = True
            opp_picked_up_now = True
    ms["prev_pickup"] = state.pickup

    hard_blocked = [False] * SIZE
    for i in obs:
        hard_blocked[i] = True
    for i in known_trails:
        hard_blocked[i] = True
    if state.placed is not None:
        hard_blocked[rc_to_idx(*state.placed.pos)] = True

    if state.opp is not None:
        opp_idx = rc_to_idx(*state.opp)
        belief = {opp_idx}
        ms["belief_t"] = t
    elif opp_picked_up_now:
        belief = {CENTRE_IDX}
        ms["belief_t"] = t
    else:
        prev_t = ms["belief_t"]
        steps = (t - prev_t) if prev_t is not None else 0
        ms["belief_t"] = t
        if prev_t is not None and steps > 0:
            for c in ms["belief"]:
                if prev_t > opp_touched[c]:
                    opp_touched[c] = prev_t
        static_block = [False] * SIZE
        for i in obs:
            static_block[i] = True
        for i in known_trails:
            static_block[i] = True
        belief = expand_belief(ms["belief"], static_block, steps)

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
                    if rem_steps >= 1:
                        belief.discard(p_idx)

        vis_set = VISION_SET[me]
        belief = {
            c for c in belief
            if c not in vis_set and c != me and (not hard_blocked[c] or c == keep_bomb_sq)
        }
        if not belief:
            belief = {
                c for c in range(SIZE)
                if not hard_blocked[c] and c not in vis_set and c != me
            }
        if not belief and b.opp_last_seen is not None:
            belief = {rc_to_idx(*b.opp_last_seen)}

    for c in belief:
        if t > opp_touched[c]:
            opp_touched[c] = t
    ms["belief"] = belief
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
            if c in belief and belief_sz <= 6:
                cell_credit[c] = 0.72
            elif t - opp_touched[c] <= 3:
                cell_credit[c] = 0.86
            else:
                cell_credit[c] = 0.93

    return hard_blocked, safe_blocked, cell_credit


def choose_rep_opps(belief: set[int], me: int) -> list[int]:
    if len(belief) <= 4:
        return list(belief)
    bl = list(belief)
    closest_me = min(bl, key=lambda c: CHEB[c][me])
    closest_c = min(bl, key=lambda c: CHEB[c][CENTRE_IDX])
    ar = sum(c // N for c in bl) / len(bl)
    ac = sum(c % N for c in bl) / len(bl)
    centroid = min(bl, key=lambda c: (c // N - ar) ** 2 + (c % N - ac) ** 2)
    farthest_me = max(bl, key=lambda c: CHEB[c][me])
    reps: list[int] = []
    for x in (closest_me, centroid, closest_c, farthest_me):
        if x not in reps:
            reps.append(x)
    return reps


def exact_small_endgame(
    me: int,
    opp_cells: tuple[int, ...],
    blocked: list[bool],
    deadline: float,
    node_limit: int = 12000,
) -> Direction | None:
    """Solve compact, fully visible endgames with simultaneous-move minimax.

    Returns None if the position is too large or the search reaches its budget,
    allowing the regular evaluator to handle uncertain or larger positions.
    """
    open_cells = [i for i, is_blocked in enumerate(blocked) if not is_blocked]
    opp_cells = tuple(dict.fromkeys(o for o in opp_cells if o != me and not blocked[o]))
    if len(open_cells) > 22 or not opp_cells or blocked[me]:
        return None

    bit = [1 << i for i in range(SIZE)]
    initial = 0
    for i, is_blocked in enumerate(blocked):
        if is_blocked:
            initial |= bit[i]
    nodes = 0
    aborted = False

    def legal(pos: int, other: int, trails: int) -> tuple[int, ...]:
        return tuple(nb for nb in NBRS_IDX[pos] if nb != other and not (trails & bit[nb]))

    def longest_path(start: int, trails: int) -> int:
        seen = trails | bit[start]
        best = 0
        stack = [(start, 0, iter(NBRS_IDX[start]))]
        while stack:
            cur, depth, nbrs = stack[-1]
            try:
                nb = next(nbrs)
            except StopIteration:
                stack.pop()
                if stack:
                    seen &= ~bit[cur]
                continue
            if not (seen & bit[nb]):
                nd = depth + 1
                if nd > best:
                    best = nd
                seen |= bit[nb]
                stack.append((nb, nd, iter(NBRS_IDX[nb])))
        return best

    def connected(a: int, b: int, trails: int) -> bool:
        seen = bit[a]
        todo = [a]
        while todo:
            cur = todo.pop()
            if cur == b:
                return True
            for nb in NBRS_IDX[cur]:
                if not (trails & bit[nb]) and not (seen & bit[nb]):
                    seen |= bit[nb]
                    todo.append(nb)
        return False

    @lru_cache(maxsize=None)
    def solve(a: int, b: int, trails: int, depth: int) -> int:
        nonlocal nodes, aborted
        nodes += 1
        if nodes > node_limit or time.perf_counter() >= deadline:
            aborted = True
            return 0
        la = legal(a, b, trails)
        lb = legal(b, a, trails)
        if not la and not lb:
            return 0
        if not la:
            return -1000 + depth
        if not lb:
            return 1000 - depth
        if not connected(a, b, trails):
            pa = longest_path(a, trails)
            pb = longest_path(b, trails)
            return (1000 - (depth + pb + 1) if pa > pb else
                    -1000 + (depth + pa + 1) if pa < pb else 0)
        if depth >= 16:
            pa = longest_path(a, trails | bit[b])
            pb = longest_path(b, trails | bit[a])
            return 500 + pa - pb if pa > pb else -500 + pa - pb if pa < pb else 0

        best_a = -2000
        for ma in la:
            worst_b = 2000
            for mb in lb:
                if ma == mb:
                    value = solve(a, b, trails | bit[ma], depth + 1)
                else:
                    value = solve(ma, mb, trails | bit[a] | bit[b], depth + 1)
                if value < worst_b:
                    worst_b = value
                if worst_b <= best_a:
                    break
            if worst_b > best_a:
                best_a = worst_b
        return best_a

    root_moves = tuple(
        d for d in NBRS_IDX[me]
        if not blocked[d] and all(d != o for o in opp_cells)
    )
    if not root_moves:
        return None
    best_move: int | None = None
    best_value = -2000
    for my_move in root_moves:
        worst = 2000
        for opp in opp_cells:
            opp_moves = legal(opp, me, initial)
            if not opp_moves:
                worst = min(worst, 1000)
                continue
            for opp_move in opp_moves:
                if my_move == opp_move:
                    value = solve(me, opp, initial | bit[my_move], 1)
                else:
                    value = solve(my_move, opp_move, initial | bit[me] | bit[opp], 1)
                if value < worst:
                    worst = value
                if worst <= best_value:
                    break
            if worst <= best_value:
                break
        if worst > best_value:
            best_value, best_move = worst, my_move
        if aborted:
            return None

    if best_move is None or aborted:
        return None
    for direction, (dr, dc) in DIR_DELTAS.items():
        r, c = divmod(me, N)
        if (r + dr) * N + c + dc == best_move:
            return direction
    return None


def evaluate_pair(
    me: int,
    opp_cells: tuple[int, ...],
    hard_blocked: list[bool],
    safe_blocked: list[bool],
    cell_credit: list[float],
    opp_is_exact: bool,
    pre_do_list: list[list[int]] | None = None,
    detailed: bool = True,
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

    # Post-move articulation check (skip in fast ply-2 inner leaves)
    split_loss = 0
    ex_eff = ex
    if detailed and ex >= 2:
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

    # Compute Voronoi territory using precomputed opponent BFS when available
    if pre_do_list is not None:
        do_list = pre_do_list
    else:
        do_list = [bfs_dist((o,), hard_blocked) for o in opp_cells]

    vor_sum = 0.0
    for do in do_list:
        mine = 0.0
        theirs = 0.0
        for c in range(SIZE):
            d_m = dm[c]
            d_o = do[c]
            if d_m >= 0 and (d_o < 0 or d_m < d_o):
                mine += cell_credit[c]
            elif d_o >= 0 and (d_m < 0 or d_o < d_m):
                theirs += cell_credit[c]
        vor_sum += (mine - theirs)
    vor = vor_sum / len(do_list)

    if not connected:
        # Unified base score (same scale as connected!) + Warnsdorff / longest-path bonus
        w_vor = W_VOR_VIS if opp_is_exact else 0.30
        score = (
            W_SAFE_SPACE * safe_space
            + W_EXP_SPACE * exp_space
            + w_vor * vor
            - W_SPLIT_PEN * split_loss
        )
        if detailed and reach_cnt <= 24:
            lp = longest_path_score(me, hard_blocked, node_budget=900)
            score += 0.35 * lp
        elif split_loss == 0:
            # Warnsdorff packing tie-breaker when cleanly inside a closed component
            score -= 0.22 * ex_eff
        if safe_space < 5 and frontier <= 1:
            score -= (5 - safe_space) * 2.5
        if opp_is_exact and count_exits(opp_cells[0], hard_blocked) == 0:
            score += 350.0
        return score

    w_vor = W_VOR_VIS if (opp_is_exact or len(opp_cells) <= 4) else W_VOR_HID
    score = (
        W_SAFE_SPACE * safe_space
        + W_EXP_SPACE * exp_space
        + w_vor * vor
        - W_SPLIT_PEN * split_loss
        + W_MOB * min(ex_eff, 5)
        - W_CENT * CHEB[me][CENTRE_IDX]
    )

    if ex_eff == 1:
        score -= 3.2

    # Blind-alley guard: penalize tiny safe pockets that rely on <= 1 unverified exit
    if safe_space < 6 and frontier <= 1:
        score -= (6 - safe_space) * 2.6

    if opp_is_exact and count_exits(opp_cells[0], hard_blocked) == 0:
        score += 350.0

    return score


def try_kill_bomb(state: TurnState, ms: dict[str, Any], hard_blocked: list[bool]) -> int | None:
    """Place bomb if opponent provably dies in 3x3 blast and we can escape adversarially."""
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
                    path = find_escape_path(me, cd, hard_blocked, me, zset)
                else:
                    was_o = hard_blocked[o]
                    hard_blocked[o] = True
                    path = find_escape_path(me, cd, hard_blocked, me, zset)
                    hard_blocked[o] = was_o
                if path is None:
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
    best_raw_space: int,
    best_safe_space: int,
    best_frontier: int,
) -> int | None:
    """Place a tactical breakout bomb only if genuinely cramped and blast opens major space."""
    if not state.has_bomb or state.placed is not None:
        return None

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

    opp_idx = rc_to_idx(*state.opp) if state.opp is not None else None
    opp_moves = (
        [nb for nb in NBRS_IDX[opp_idx] if not hard_blocked[nb] and nb != me] or [opp_idx]
        if opp_idx is not None
        else [me]
    )

    was_me = hard_blocked[me]
    hard_blocked[me] = True
    try:
        for cd in (2, 3, 4, 5):
            if opp_idx is not None:
                # If opponent is close enough to interfere over `cd` turns, require
                # conservative clearance unless we are already nearly dead (<= 4 cells).
                if CHEB[me][opp_idx] <= cd + 1 and best_raw_space > 4:
                    # Also block cells within 1 step of opp_idx to guard 2-move blocks
                    opp_threat = [nb for nb in NBRS_IDX[opp_idx] if not hard_blocked[nb]]
                    saved_t = [(c, hard_blocked[c]) for c in opp_threat]
                    for c in opp_threat:
                        hard_blocked[c] = True
                    path, post_space = find_best_escape_post_space(
                        me, cd, hard_blocked, me, zset, post_blocked
                    )
                    for c, prev_v in saved_t:
                        hard_blocked[c] = prev_v
                    if path is None:
                        post_space = 0
                else:
                    worst_post = 999
                    for o in opp_moves:
                        if o == opp_idx:
                            path, p_space = find_best_escape_post_space(
                                me, cd, hard_blocked, me, zset, post_blocked
                            )
                        else:
                            was_o = hard_blocked[o]
                            hard_blocked[o] = True
                            path, p_space = find_best_escape_post_space(
                                me, cd, hard_blocked, me, zset, post_blocked
                            )
                            hard_blocked[o] = was_o
                        if path is None:
                            worst_post = 0
                            break
                        if p_space < worst_post:
                            worst_post = p_space
                    post_space = worst_post
            else:
                _, post_space = find_best_escape_post_space(
                    me, cd, hard_blocked, me, zset, post_blocked
                )

            if post_space <= 0:
                continue

            if (best_raw_space <= 4 and post_space >= best_raw_space + 2) or (
                post_space >= best_raw_space + 8
            ):
                return cd
    finally:
        hard_blocked[me] = was_me
    return None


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
    node_limit = 500

    def dfs(cur: int, step: int) -> int:
        nonlocal nodes
        if step == steps_to_end:
            return steps_to_end
        if nodes >= node_limit:
            return step
        nodes += 1
        nxt_step = step + 1
        best = step
        # Prefer staying outside zset and farther from bomb first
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


def choose(state: TurnState, ms: dict[str, Any]) -> Action:
    t0 = time.perf_counter()
    rng: random.Random = ms["rng"]
    b = state.board
    me = rc_to_idx(*state.pos)

    hard_blocked, safe_blocked, cell_credit = sync_memory(state, ms)
    bomb_idx = rc_to_idx(*state.placed.pos) if state.placed is not None else None

    # Compute a legal fallback move BEFORE any search (excluding placed-bomb square)
    legal_all = b.legal_moves()
    fallback_dirs = [
        d for d in legal_all
        if (c := b.simulate_move(d)) is not None and rc_to_idx(*c) != bomb_idx
    ]
    if not fallback_dirs:
        fallback_dirs = legal_all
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

    kill_cd = try_kill_bomb(state, ms, hard_blocked)
    if kill_cd is not None:
        ms["my_bomb_pos"] = me
        ms["my_cd"] = kill_cd
        ms["intended_move"] = me
        return place_bomb(kill_cd)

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

    hard_stop = _search_deadline(state, t0)
    opp_visible = state.opp is not None
    opp_cells = (rc_to_idx(*state.opp),) if opp_visible else tuple(ms["belief"])

    # Tiny, high-information endgames are cheap enough to solve exactly. This
    # replaces the heuristic search only when the whole known board is small;
    # larger or foggy positions continue through the normal evaluator.
    exact_opponents = (
        (rc_to_idx(*state.opp),) if opp_visible
        else tuple(ms["belief"]) if len(ms["belief"]) <= 2
        else ()
    )
    if exact_opponents and state.placed is None and not state.has_bomb:
        exact = exact_small_endgame(
            me, exact_opponents, eval_hard,
            min(hard_stop, t0 + 0.08),
        )
        if exact is not None and any(d == exact for d, _ in pool):
            ms["intended_move"] = rc_to_idx(*b.simulate_move(exact))
            return move(exact)

    if state.has_bomb and state.placed is None:
        best_raw = 0
        best_safe = 0
        best_front = 0
        eval_hard[me] = True
        eval_safe[me] = True
        for _, m in pool:
            raw_sp = bfs_count(m, eval_hard)
            sf_sp, fr = safe_pocket_and_frontier(m, eval_safe, eval_hard)
            if raw_sp > best_raw:
                best_raw = raw_sp
                best_safe = sf_sp
                best_front = fr
        eval_hard[me] = False
        eval_safe[me] = False

        brk_cd = try_breakout_bomb(state, ms, hard_blocked, best_raw, best_safe, best_front)
        if brk_cd is not None:
            ms["my_bomb_pos"] = me
            ms["my_cd"] = brk_cd
            ms["intended_move"] = me
            return place_bomb(brk_cd)

    # Forced turns need no positional search once tactical bomb choices are checked.
    if len(pool) == 1:
        ms["intended_move"] = pool[0][1]
        return move(pool[0][0])

    scored: list[tuple[Direction, int, float]] = []

    if opp_visible:
        opp = rc_to_idx(*state.opp)
        opp_moves = [nb for nb in NBRS_IDX[opp] if not eval_hard[nb] and nb != me] or [opp]
        w_min = 0.80 if CHEB[me][opp] <= 2 else 0.68
        w_avg = 1.0 - w_min

        ply1_details: list[tuple[Direction, int, float, list[tuple[float, int]]]] = []
        for d, m in pool:
            vals: list[tuple[float, int]] = []
            for o in opp_moves:
                if o == m:
                    was_m = eval_hard[m]
                    was_sm = eval_safe[m]
                    eval_hard[m] = True
                    eval_safe[m] = True
                    v = evaluate_pair(
                        me, (opp,), eval_hard, eval_safe, eval_credit,
                        opp_is_exact=True, detailed=True,
                    )
                    eval_hard[m] = was_m
                    eval_safe[m] = was_sm
                else:
                    was_me = eval_hard[me]
                    was_o = eval_hard[opp]
                    was_sme = eval_safe[me]
                    was_so = eval_safe[opp]
                    eval_hard[me] = True
                    eval_hard[opp] = True
                    eval_safe[me] = True
                    eval_safe[opp] = True
                    v = evaluate_pair(
                        m, (o,), eval_hard, eval_safe, eval_credit,
                        opp_is_exact=True, detailed=True,
                    )
                    eval_hard[me] = was_me
                    eval_hard[opp] = was_o
                    eval_safe[me] = was_sme
                    eval_safe[opp] = was_so
                vals.append((v, o))
            raw_vals = [x[0] for x in vals]
            p1 = w_min * min(raw_vals) + w_avg * (sum(raw_vals) / len(raw_vals))
            ply1_details.append((d, m, p1, vals))

        ply1_details.sort(key=lambda x: x[2], reverse=True)
        top_score = ply1_details[0][2]
        for idx_c, (d, m, p1, vals) in enumerate(ply1_details):
            if (
                len(pool) > 1
                and idx_c < 3
                and p1 >= top_score - 20.0
                and time.perf_counter() < hard_stop
            ):
                vals.sort(key=lambda x: x[0])
                p2_worst: list[float] = []
                for _, o in vals[:2]:
                    if o == m:
                        next_me, next_opp, added = me, opp, (m,)
                    else:
                        next_me, next_opp, added = m, o, (me, opp)

                    saved = [(c, eval_hard[c], eval_safe[c]) for c in added]
                    for c in added:
                        eval_hard[c] = True
                        eval_safe[c] = True

                    m2_list = [nb for nb in NBRS_IDX[next_me] if not eval_hard[nb] and nb != next_opp]
                    o2_list = [nb for nb in NBRS_IDX[next_opp] if not eval_hard[nb] and nb != next_me] or [next_opp]
                    # Rank all simultaneous continuations before pruning; the first
                    # three geometric neighbors are not a meaningful sample.
                    m2_list.sort(key=lambda x: evaluate_pair(
                        x, (next_opp,), eval_hard, eval_safe, eval_credit,
                        opp_is_exact=True, detailed=False), reverse=True)
                    o2_list.sort(key=lambda x: evaluate_pair(
                        next_me, (x,), eval_hard, eval_safe, eval_credit,
                        opp_is_exact=True, detailed=False))
                    if not m2_list:
                        p2_worst.append(-500.0)
                    else:
                        best_m2 = -1e9
                        for m2 in m2_list[:3]:
                            o2_vals: list[float] = []
                            for o2 in o2_list[:3]:
                                if o2 == m2:
                                    w2, ws2 = eval_hard[m2], eval_safe[m2]
                                    eval_hard[m2] = True
                                    eval_safe[m2] = True
                                    vv = evaluate_pair(
                                        next_me, (next_opp,), eval_hard, eval_safe, eval_credit,
                                        opp_is_exact=True, detailed=False,
                                    )
                                    eval_hard[m2], eval_safe[m2] = w2, ws2
                                else:
                                    w_a, w_b = eval_hard[next_me], eval_hard[next_opp]
                                    ws_a, ws_b = eval_safe[next_me], eval_safe[next_opp]
                                    eval_hard[next_me] = True
                                    eval_hard[next_opp] = True
                                    eval_safe[next_me] = True
                                    eval_safe[next_opp] = True
                                    vv = evaluate_pair(
                                        m2, (o2,), eval_hard, eval_safe, eval_credit,
                                        opp_is_exact=True, detailed=False,
                                    )
                                    eval_hard[next_me], eval_hard[next_opp] = w_a, w_b
                                    eval_safe[next_me], eval_safe[next_opp] = ws_a, ws_b
                                o2_vals.append(vv)
                            m2_val = w_min * min(o2_vals) + w_avg * (sum(o2_vals) / len(o2_vals))
                            if m2_val > best_m2:
                                best_m2 = m2_val
                        p2_worst.append(best_m2)

                    for c, wh, ws in saved:
                        eval_hard[c] = wh
                        eval_safe[c] = ws

                p2 = w_min * min(p2_worst) + w_avg * (sum(p2_worst) / len(p2_worst))
                final_val = 0.35 * p1 + 0.65 * p2
            else:
                final_val = p1
            scored.append((d, m, final_val))
    else:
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
        opp_tuple = tuple(nxt_opp)

        was_me = eval_hard[me]
        was_sme = eval_safe[me]
        eval_hard[me] = True
        eval_safe[me] = True
        try:
            reps = opp_tuple if len(opp_tuple) <= 4 else tuple(choose_rep_opps(nxt_opp, me))
            pre_do = [bfs_dist((o,), eval_hard) for o in reps]
            for d, m in pool:
                val = evaluate_pair(
                    m, opp_tuple, eval_hard, eval_safe, eval_credit,
                    opp_is_exact=False, pre_do_list=pre_do, detailed=True,
                )
                scored.append((d, m, val))
        finally:
            eval_hard[me] = was_me
            eval_safe[me] = was_sme

    # Bomb pickup routing bonus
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
                            bonus = 6.5 if (opp_dist_c < 0 or opp_dist_c > 1) else 2.0
                            scored[i] = (d, m, val + bonus)
                    elif opp_dist_c < 0 or my_dist_c <= opp_dist_c + 1:
                        dm_m = bfs_dist((m,), eval_hard)
                        d_after = dm_m[CENTRE_IDX]
                        if d_after >= 0:
                            scored[i] = (d, m, val + 1.2 * (my_dist_c - d_after))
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
        return choose(state, match_state)
    except Exception:  # never crash: fall back to any legal move avoiding bomb square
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


if __name__ == "__main__":
    run_agent(setup_match, on_turn, on_match_end, tournament_state)
