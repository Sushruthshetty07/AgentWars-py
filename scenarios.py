"""Late-game scenario suite (35 crowded-board endgames with brute-force optimal answers).

Covers 5 categories with 60-75 of 81 cells blocked:
  (a) Short pocket ending at an obstacle vs longer path elsewhere
  (b) Two disconnected regions of different sizes (including exact race comparisons)
  (c) Long path with smaller cell count vs shorter path with larger cell count
  (d) Tight race where opponent is nearby / 1 move ahead and regions touch
  (e) Safe breakout bomb positions (verified escape + post-blast path gain)

Usage:
    python scenarios.py [bot_module=play_v2]
"""

from __future__ import annotations

import importlib
import random
import sys
from dataclasses import dataclass
from typing import Any

from client import StartInfo, TurnState
from client.board import BoardState
from client.types import DIR_DELTAS, DIRECTIONS

N = 9
SIZE = N * N
ALL_CELLS = [(r, c) for r in range(N) for c in range(N)]

NBRS: dict[tuple[int, int], list[tuple[int, int]]] = {
    (r, c): [
        (r + dr, c + dc)
        for dr, dc in DIR_DELTAS.values()
        if 0 <= r + dr < N and 0 <= c + dc < N
    ]
    for r, c in ALL_CELLS
}
DELTA_TO_DIR = {v: k for k, v in DIR_DELTAS.items()}


def _zone(p: tuple[int, int]) -> set[tuple[int, int]]:
    return {
        (p[0] + dr, p[1] + dc)
        for dr in (-1, 0, 1)
        for dc in (-1, 0, 1)
        if 0 <= p[0] + dr < N and 0 <= p[1] + dc < N
    }


def exact_longest_path(
    start: tuple[int, int], blocked: set[tuple[int, int]]
) -> int:
    """Exact longest simple path (number of moves after `start`, 0 if stuck on next turn)."""
    best = 0
    seen = set(blocked) | {start}

    def dfs(cur: tuple[int, int], steps: int) -> None:
        nonlocal best
        if steps > best:
            best = steps
        for nb in NBRS[cur]:
            if nb not in seen:
                seen.add(nb)
                dfs(nb, steps + 1)
                seen.remove(nb)

    dfs(start, 0)
    return best


def _can_escape_bomb(
    start: tuple[int, int],
    cd: int,
    blocked: set[tuple[int, int]],
    bomb_cell: tuple[int, int],
) -> list[tuple[int, int]] | None:
    """Return a path of `cd` moves ending outside zone(bomb_cell), or None."""
    z = _zone(bomb_cell)
    seen = set(blocked) | {start, bomb_cell}
    path: list[tuple[int, int]] = []

    def dfs(cur: tuple[int, int], left: int) -> bool:
        if left == 0:
            return cur not in z
        for nb in NBRS[cur]:
            if nb not in seen:
                seen.add(nb)
                path.append(nb)
                if dfs(nb, left - 1):
                    return True
                path.pop()
                seen.remove(nb)
        return False

    return list(path) if dfs(start, cd) else None


def _exact_game_value(
    pos_a: tuple[int, int],
    pos_b: tuple[int, int],
    trails: set[tuple[int, int]],
    obstacles: set[tuple[int, int]],
    depth: int = 0,
    max_depth: int = 16,
    memo: dict[tuple[Any, ...], int] | None = None,
) -> int:
    """Exact simultaneous-move worst-case minimax value for A (+1000-depth win, 0 draw, -1000+depth loss)."""
    if memo is None:
        memo = {}
    blocked = obstacles | trails
    la = [nb for nb in NBRS[pos_a] if nb not in blocked and nb != pos_b]
    lb = [nb for nb in NBRS[pos_b] if nb not in blocked and nb != pos_a]
    if not la and not lb:
        return 0
    if not la:
        return -1000 + depth
    if not lb:
        return 1000 - depth
    if depth >= max_depth:
        lp_a = exact_longest_path(pos_a, blocked | {pos_b})
        lp_b = exact_longest_path(pos_b, blocked | {pos_a})
        if lp_a > lp_b:
            return 500 + (lp_a - lp_b)
        if lp_a < lp_b:
            return -500 + (lp_a - lp_b)
        return 0

    # If regions are disconnected, exact longest-path race decides the outcome immediately
    # Check connectivity via quick BFS
    seen = {pos_a}
    q = [pos_a]
    connected = False
    while q:
        x = q.pop()
        if x == pos_b:
            connected = True
            break
        for nb in NBRS[x]:
            if nb not in blocked and nb not in seen:
                seen.add(nb)
                q.append(nb)
    if not connected:
        lp_a = exact_longest_path(pos_a, blocked)
        lp_b = exact_longest_path(pos_b, blocked)
        if lp_a > lp_b:
            return 1000 - (depth + lp_b + 1)
        if lp_a < lp_b:
            return -1000 + (depth + lp_a + 1)
        return 0

    key = (pos_a, pos_b, frozenset(trails))
    if key in memo:
        return memo[key]

    best_a = -999999
    for ma in la:
        worst_b = 999999
        for mb in lb:
            if ma == mb:
                tr2 = trails | {ma}
                v = _exact_game_value(pos_a, pos_b, tr2, obstacles, depth + 1, max_depth, memo)
            else:
                tr2 = trails | {pos_a, pos_b}
                v = _exact_game_value(ma, mb, tr2, obstacles, depth + 1, max_depth, memo)
            if v < worst_b:
                worst_b = v
            if worst_b <= best_a:
                break
        if worst_b > best_a:
            best_a = worst_b
    memo[key] = best_a
    return best_a


@dataclass
class Scenario:
    name: str
    category: str  # 'a', 'b', 'c', 'd', 'e'
    pos: tuple[int, int]
    opp: tuple[int, int]
    obstacles: set[tuple[int, int]]
    trails: set[tuple[int, int]]
    has_bomb: bool = False
    pickup: bool = False
    t: int = 24
    best_actions: list[str] = None  # e.g. ['N', 'NW'] or ['BOMB:2']
    note: str = ""


def solve_scenario(sc: Scenario) -> list[str]:
    """Compute brute-force optimal action(s) for `sc`."""
    blocked = sc.obstacles | sc.trails
    la = [nb for nb in NBRS[sc.pos] if nb not in blocked and nb != sc.opp]
    lb = [nb for nb in NBRS[sc.opp] if nb not in blocked and nb != sc.pos]
    memo: dict[tuple[Any, ...], int] = {}

    action_vals: dict[str, int] = {}
    for ma in la:
        d = DELTA_TO_DIR[(ma[0] - sc.pos[0], ma[1] - sc.pos[1])]
        if not lb:
            action_vals[d] = 1000
            continue
        worst = 999999
        for mb in lb:
            if ma == mb:
                v = _exact_game_value(sc.pos, sc.opp, sc.trails | {ma}, sc.obstacles, 1, 14, memo)
            else:
                v = _exact_game_value(ma, mb, sc.trails | {sc.pos, sc.opp}, sc.obstacles, 1, 14, memo)
            if v < worst:
                worst = v
        action_vals[d] = worst

    if sc.has_bomb:
        z = _zone(sc.pos)
        for cd in (2, 3, 4, 5):
            # Verify escape against every legal move of opponent on placement turn
            ok_all = True
            worst_bomb = 999999
            for mb in (lb or [sc.opp]):
                esc = _can_escape_bomb(sc.pos, cd, blocked | ({mb} if mb != sc.opp else set()), sc.pos)
                if esc is None:
                    ok_all = False
                    break
                # Evaluate post-blast survival approximation
                end_a = esc[-1]
                post_trails = (sc.trails - z) | {p for p in esc[:-1] if p not in z}
                lp_a = exact_longest_path(end_a, sc.obstacles | post_trails)
                lp_b = exact_longest_path(mb, sc.obstacles | (post_trails - z))
                score = (1000 - cd) if lp_a > lp_b else (-1000 + cd if lp_a < lp_b else 0)
                if score < worst_bomb:
                    worst_bomb = score
            if ok_all:
                action_vals[f"BOMB:{cd}"] = worst_bomb

    if not action_vals:
        return []
    best_v = max(action_vals.values())
    return [k for k, v in action_vals.items() if v == best_v]


def make_grid_scenario(
    name: str,
    cat: str,
    open_cells: list[tuple[int, int]],
    obstacles: list[tuple[int, int]],
    pos: tuple[int, int],
    opp: tuple[int, int],
    has_bomb: bool = False,
    pickup: bool = False,
    note: str = "",
) -> Scenario:
    """Create a crowded board scenario where everything not in `open_cells | obstacles | {pos, opp}` is a trail."""
    obs_set = set(obstacles)
    keep = set(open_cells) | obs_set | {pos, opp}
    trails = {c for c in ALL_CELLS if c not in keep}
    sc = Scenario(
        name=name,
        category=cat,
        pos=pos,
        opp=opp,
        obstacles=obs_set,
        trails=trails,
        has_bomb=has_bomb,
        pickup=pickup,
        note=note,
    )
    assert 60 <= len(obs_set | trails) <= 75, f"{name} has {len(obs_set | trails)} blocked (expected 60..75)"
    sc.best_actions = solve_scenario(sc)
    return sc


def build_scenarios() -> list[Scenario]:
    scenarios: list[Scenario] = []

    # --- Category (a): Short pocket ending at obstacle vs longer path elsewhere (7 cases) ---
    # 1. Exact reproduction of user's real practice loss structure: bottom-row pocket with obstacle above
    scenarios.append(make_grid_scenario(
        "a1_real_loss_bottom_pocket", "a",
        open_cells=[(8, 3), (8, 5), (7, 3), (6, 3), (5, 3), (5, 4), (5, 5), (8, 0), (7, 0), (6, 0), (5, 0), (4, 0), (3, 0)],
        obstacles=[(7, 4), (1, 4)],
        pos=(8, 4), opp=(8, 1),
        note="Bottom row (8,4) with obstacle (7,4) above: E(8,5) is 1-cell trap, W(8,3)->up is 6-step path",
    ))
    scenarios.append(make_grid_scenario(
        "a2_pocket_vs_corridor", "a",
        open_cells=[(1, 1), (0, 1), (0, 2), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1), (7, 6), (7, 7), (7, 8)],
        obstacles=[(0, 3), (8, 5)],
        pos=(1, 2), opp=(6, 7),
        note="NW pocket {(1,1),(0,1),(0,2)} ends at obstacle (0,3) vs long SW column path",
    ))
    scenarios.append(make_grid_scenario(
        "a3_top_rim_obstacle_trap", "a",
        open_cells=[(0, 5), (0, 6), (0, 7), (1, 4), (2, 4), (3, 4), (4, 4), (5, 4), (6, 4), (8, 0), (8, 1)],
        obstacles=[(0, 8), (8, 0)],
        pos=(0, 4), opp=(7, 0),
        note="E along top rim (0,5..0,7) ends at obstacle (0,8) [3 cells] vs S column (1,4..6,4) [6 cells]",
    ))
    scenarios.append(make_grid_scenario(
        "a4_diagonal_pocket_vs_snake", "a",
        open_cells=[(2, 6), (1, 7), (2, 7), (3, 5), (4, 5), (5, 5), (6, 5), (6, 6), (6, 7), (1, 0), (2, 0), (3, 0)],
        obstacles=[(0, 8), (8, 0)],
        pos=(2, 5), opp=(0, 0),
        note="NE 3-cell pocket vs S-SE 6-cell snake",
    ))
    scenarios.append(make_grid_scenario(
        "a5_left_edge_pocket_vs_center", "a",
        open_cells=[(4, 0), (5, 0), (6, 0), (3, 1), (2, 2), (2, 3), (2, 4), (2, 5), (2, 6), (8, 7), (8, 8)],
        obstacles=[(7, 0), (1, 8)],
        pos=(3, 0), opp=(7, 8),
        note="S down left edge hits obstacle (7,0) [3 cells] vs NE into center [6 cells]",
    ))
    scenarios.append(make_grid_scenario(
        "a6_right_edge_hook_vs_inner", "a",
        open_cells=[(4, 8), (5, 8), (6, 8), (3, 7), (2, 7), (1, 6), (1, 5), (1, 4), (1, 3), (8, 0), (8, 1), (7, 0)],
        obstacles=[(7, 8), (1, 0)],
        pos=(3, 8), opp=(6, 0),
        note="S along col 8 hits obstacle (7,8) [3 cells] vs NW hook [6 cells]",
    ))
    scenarios.append(make_grid_scenario(
        "a7_corner_box_vs_tail", "a",
        open_cells=[(7, 7), (8, 7), (8, 6), (6, 6), (5, 6), (4, 6), (3, 6), (2, 6), (1, 0), (2, 0)],
        obstacles=[(8, 8), (0, 0)],
        pos=(7, 6), opp=(0, 1),
        note="SE pocket around (8,8) [3 cells] vs N path [5 cells]",
    ))

    # --- Category (b): Two disconnected regions of different sizes (7 cases) ---
    scenarios.append(make_grid_scenario(
        "b1_split_big_vs_small", "b",
        open_cells=[(3, 1), (2, 1), (1, 1), (5, 1), (6, 1), (7, 1), (7, 2), (7, 3), (7, 4), (1, 7), (2, 7), (3, 7), (4, 7), (5, 7)],
        obstacles=[(0, 5), (8, 3)],
        pos=(4, 1), opp=(0, 7),
        note="Choice between 3-cell north branch vs 7-cell south branch against 5-cell opp",
    ))
    scenarios.append(make_grid_scenario(
        "b2_avoid_losing_split", "b",
        open_cells=[(2, 3), (2, 2), (2, 1), (2, 0), (3, 4), (4, 4), (5, 4), (5, 5), (5, 6), (5, 7), (8, 0), (8, 1), (8, 2), (8, 3), (8, 4)],
        obstacles=[(1, 5), (7, 3)],
        pos=(2, 4), opp=(7, 0),
        note="W path has 4 cells (loses to opp 5), SE path has 6 cells (beats opp 5)",
    ))
    scenarios.append(make_grid_scenario(
        "b3_exact_margin_6_vs_5", "b",
        open_cells=[(1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (2, 1), (3, 1), (4, 1), (5, 1), (7, 5), (7, 6), (7, 7), (7, 8), (8, 8)],
        obstacles=[(0, 0), (8, 0)],
        pos=(1, 1), opp=(7, 4),
        note="E has 6 cells vs opp 5 (wins); S has 4 cells (loses)",
    ))
    scenarios.append(make_grid_scenario(
        "b4_smaller_opp_beat_margin", "b",
        open_cells=[(4, 3), (4, 2), (4, 1), (4, 0), (5, 4), (6, 4), (7, 4), (7, 5), (7, 6), (0, 7), (0, 8), (1, 8)],
        obstacles=[(3, 3), (5, 5)],
        pos=(4, 4), opp=(0, 6),
        note="Opp has 3 cells; SE has 5 cells (wins), W has 4 cells (wins too, SE bigger)",
    ))
    scenarios.append(make_grid_scenario(
        "b5_fork_5_vs_8_against_6", "b",
        open_cells=[(6, 2), (6, 3), (6, 4), (6, 5), (6, 6), (5, 1), (4, 1), (3, 1), (2, 1), (1, 1), (1, 2), (1, 3), (1, 4), (0, 6), (0, 7), (0, 8), (1, 8), (2, 8), (3, 8)],
        obstacles=[(7, 1), (1, 7)],
        pos=(6, 1), opp=(0, 5),
        note="Opp has 6 cells; E has 5 (loses), N has 8 (wins)",
    ))
    scenarios.append(make_grid_scenario(
        "b6_dual_chamber_bridge", "b",
        open_cells=[(3, 5), (3, 6), (3, 7), (2, 4), (1, 4), (0, 4), (0, 5), (0, 6), (8, 0), (8, 1), (8, 2), (8, 3)],
        obstacles=[(4, 4), (4, 8)],
        pos=(3, 4), opp=(7, 0),
        note="E has 3 cells, N has 5 cells vs opp 4 cells",
    ))
    scenarios.append(make_grid_scenario(
        "b7_long_branch_vs_short_branch", "b",
        open_cells=[(5, 5), (5, 6), (5, 7), (5, 8), (4, 3), (3, 3), (2, 3), (1, 3), (0, 3), (0, 4), (0, 5), (8, 0), (7, 0), (6, 0), (5, 0), (4, 0)],
        obstacles=[(6, 4), (2, 4)],
        pos=(5, 4), opp=(8, 1),
        note="E has 4 cells, NW has 7 cells vs opp 5 cells",
    ))

    # --- Category (c): Long path with smaller cell count vs shorter path with larger cell count (7 cases) ---
    # Single entry `m` into a 9-10 cell cluster of separated spokes (max path 4-5) vs smaller pure chain (path 7-8)
    # --- Category (c): Long path with smaller cell count vs shorter path with larger cell count (7 cases) ---
    # Single entry `m` into a 7-cell two-spoke hub (max path = 4) vs 5-cell chain (path = 5) against opp path = 4
    scenarios.append(make_grid_scenario(
        "c1_chain5_vs_hub7", "c",
        open_cells=[(4, 2), (4, 1), (4, 0), (5, 0), (6, 0),
                    (4, 4), (3, 5), (2, 6), (1, 7), (5, 5), (6, 6), (7, 7),
                    (0, 0), (0, 1), (0, 2), (0, 3)],
        obstacles=[(3, 3), (5, 3)],
        pos=(4, 3), opp=(0, 4),
        note="W=5 cells (path=5) vs E=7 cells (two spokes, max path=4) vs opp=4",
    ))
    scenarios.append(make_grid_scenario(
        "c2_snake5_vs_hub7", "c",
        open_cells=[(2, 2), (2, 1), (2, 0), (1, 0), (0, 0),
                    (2, 4), (1, 5), (0, 6), (0, 7), (3, 5), (4, 6), (5, 7),
                    (8, 0), (8, 1), (8, 2), (8, 3)],
        obstacles=[(1, 3), (3, 3)],
        pos=(2, 3), opp=(8, 4),
        note="W=5 cells (path=5) vs E=7 cells (two separated spokes, max path=4) vs opp=4",
    ))
    scenarios.append(make_grid_scenario(
        "c3_corridor5_vs_hub7", "c",
        open_cells=[(5, 2), (5, 1), (5, 0), (6, 0), (7, 0),
                    (5, 4), (4, 5), (3, 6), (2, 7), (6, 5), (7, 6), (8, 7),
                    (0, 0), (0, 1), (0, 2), (0, 3)],
        obstacles=[(4, 3), (6, 3)],
        pos=(5, 3), opp=(0, 4),
        note="W=5 cells (path=5) vs E=7 cells (two spokes, max path=4) vs opp=4",
    ))
    scenarios.append(make_grid_scenario(
        "c4_loop5_vs_hub7", "c",
        open_cells=[(3, 3), (3, 2), (3, 1), (2, 1), (1, 1),
                    (3, 5), (2, 6), (1, 7), (0, 8), (4, 6), (5, 7), (6, 8),
                    (8, 1), (8, 2), (8, 3), (8, 4)],
        obstacles=[(2, 4), (4, 4)],
        pos=(3, 4), opp=(8, 0),
        note="W=5 cells (path=5) vs E=7 cells (two spokes, max path=4) vs opp=4",
    ))
    scenarios.append(make_grid_scenario(
        "c5_vertical5_vs_hub7", "c",
        open_cells=[(5, 5), (6, 5), (7, 5), (8, 5), (8, 6),
                    (3, 5), (2, 4), (1, 3), (0, 2), (2, 6), (1, 7), (0, 8),
                    (4, 0), (5, 0), (6, 0), (7, 0)],
        obstacles=[(4, 4), (4, 6)],
        pos=(4, 5), opp=(3, 0),
        note="S=5 cells (path=5) vs N=7 cells (two spokes, max path=4) vs opp=4",
    ))
    scenarios.append(make_grid_scenario(
        "c6_chain5_vs_hub7", "c",
        open_cells=[(1, 2), (1, 1), (1, 0), (2, 0), (3, 0),
                    (1, 4), (0, 5), (0, 6), (0, 7), (2, 5), (3, 6), (4, 7),
                    (8, 3), (8, 4), (8, 5), (8, 6)],
        obstacles=[(0, 3), (2, 3)],
        pos=(1, 3), opp=(8, 2),
        note="W=5 cells (path=5) vs E=7 cells (two spokes, max path=4) vs opp=4",
    ))
    scenarios.append(make_grid_scenario(
        "c7_clean5_vs_hub7", "c",
        open_cells=[(6, 5), (6, 6), (6, 7), (6, 8), (7, 8),
                    (6, 3), (5, 2), (4, 1), (3, 0), (7, 2), (8, 1), (8, 0),
                    (0, 2), (0, 3), (0, 4), (0, 5)],
        obstacles=[(5, 4), (7, 4)],
        pos=(6, 4), opp=(0, 6),
        note="E=5 cells (path=5) vs W=7 cells (two spokes, max path=4) vs opp=4",
    ))

    # --- Category (d): Tight race where opponent is nearby / 1 move ahead and regions touch (7 cases) ---
    scenarios.append(make_grid_scenario(
        "d1_cut_opp_before_escape", "d",
        open_cells=[(4, 4), (4, 5), (3, 5), (2, 5), (1, 5), (4, 2), (4, 1), (4, 0), (5, 0), (6, 0)],
        obstacles=[(3, 3), (5, 3)],
        pos=(4, 3), opp=(5, 5),
        note="Moving E to (4,4) races/cuts opp from (4,5) vs retreating W",
    ))
    scenarios.append(make_grid_scenario(
        "d2_avoid_1step_cut_into_pocket", "d",
        open_cells=[(7, 4), (7, 5), (7, 6), (6, 3), (5, 3), (4, 3), (3, 3), (2, 3), (5, 5), (5, 6)],
        obstacles=[(8, 4), (6, 4)],
        pos=(7, 3), opp=(6, 5),
        note="Moving E to (7,4) lets opp cut at (7,5) or trap vs moving N to (6,3)",
    ))
    scenarios.append(make_grid_scenario(
        "d3_collision_wins_or_escapes", "d",
        open_cells=[(2, 3), (2, 4), (2, 5), (1, 2), (0, 2), (0, 1), (0, 0), (3, 5), (4, 5), (5, 5)],
        obstacles=[(1, 4), (3, 2)],
        pos=(2, 2), opp=(1, 5),
        note="Tight tactical race on touching paths",
    ))
    scenarios.append(make_grid_scenario(
        "d4_bottom_row_2_squares_apart", "d",
        open_cells=[(8, 3), (8, 5), (8, 6), (8, 7), (7, 2), (6, 2), (5, 2), (4, 2), (7, 7), (6, 7)],
        obstacles=[(7, 4), (7, 5)],
        pos=(8, 4), opp=(8, 6),
        note="Bottom row 2 squares apart; opp threatens to walk left or up; W escapes to 5-cell tail",
    ))
    scenarios.append(make_grid_scenario(
        "d5_opp_1_move_ahead_side_branch", "d",
        open_cells=[(3, 4), (3, 5), (3, 6), (2, 6), (1, 6), (4, 2), (5, 2), (6, 2), (7, 2), (8, 2), (4, 6), (5, 6)],
        obstacles=[(2, 3), (4, 4)],
        pos=(3, 3), opp=(3, 5),
        note="Opp at (3,5) reaches (3,4) faster; SW to (4,2) claims 5-cell safe leg",
    ))
    scenarios.append(make_grid_scenario(
        "d6_squeeze_in_corridor", "d",
        open_cells=[(5, 4), (5, 5), (5, 6), (4, 6), (3, 6), (6, 3), (7, 3), (8, 3), (8, 4), (8, 5), (2, 6)],
        obstacles=[(4, 3), (6, 5)],
        pos=(5, 3), opp=(5, 5),
        note="S into (6,3..8,5) wins race vs contesting (5,4)",
    ))
    scenarios.append(make_grid_scenario(
        "d7_avoid_mutual_trap_when_ahead", "d",
        open_cells=[(1, 4), (1, 3), (1, 2), (2, 2), (3, 2), (4, 2), (5, 2), (1, 6), (1, 7), (2, 7)],
        obstacles=[(0, 5), (2, 5)],
        pos=(1, 5), opp=(0, 6),
        note="Opp at (0,6) only has 3 cells on right; W to (1,4) claims 6 cells without collision",
    ))

    # --- Category (e): Breakout bomb possible and safe (7 cases) ---
    scenarios.append(make_grid_scenario(
        "e1_breakout_opens_board", "e",
        # A at (4,4) with bomb, only (4,5)->(4,6) open (2 steps), surrounded by trails in zone((4,4))
        # Outside zone((4,4)), (4,6) is dead end by itself, OR (4,6) connects to nothing, but blast clears (3,4)->(2,4)->(1,4)->(0,4)->(0,3)->(0,2)!
        open_cells=[(4, 5), (4, 6), (2, 4), (1, 4), (0, 4), (0, 3), (0, 2), (0, 1), (8, 0), (8, 1), (8, 2), (8, 3)],
        obstacles=[(5, 5), (7, 7)],
        pos=(4, 4), opp=(8, 4), has_bomb=True,
        note="Without bomb only 2 moves; BOMB(2) clears (3,4) opening 6+ more moves",
    ))
    scenarios.append(make_grid_scenario(
        "e2_breakout_cd2_corner", "e",
        open_cells=[(1, 2), (1, 3), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1), (8, 1), (8, 7), (8, 8), (7, 8)],
        obstacles=[(0, 1), (7, 7)],
        pos=(1, 1), opp=(6, 8), has_bomb=True,
        note="A at (1,1) only has (1,2)->(1,3) [2 moves]; BOMB(2) blows open (2,1)->(3,1..8,1) [6 more moves]",
    ))
    scenarios.append(make_grid_scenario(
        "e3_breakout_cd3_twist", "e",
        open_cells=[(6, 5), (6, 6), (6, 7), (4, 4), (3, 4), (2, 4), (1, 4), (0, 4), (0, 3), (0, 0), (1, 0), (2, 0), (3, 0)],
        obstacles=[(7, 5), (3, 1)],
        pos=(6, 4), opp=(4, 0), has_bomb=True,
        note="A at (6,4) has 3 moves to (6,7); BOMB(3) clears (5,4) opening 5+ extra cells",
    ))
    scenarios.append(make_grid_scenario(
        "e4_breakout_cd2_bottom_pocket", "e",
        open_cells=[(8, 5), (8, 6), (6, 4), (5, 4), (4, 4), (3, 4), (2, 4), (1, 4), (0, 4), (0, 0), (1, 0), (2, 0), (3, 0)],
        obstacles=[(7, 4), (0, 1)],
        pos=(8, 4), opp=(4, 0), has_bomb=True,
        note="A at (8,4) below obstacle (7,4) has only (8,5)->(8,6); BOMB(2) clears (7,3)/(7,5) to reach (6,4..0,4)",
    ))
    scenarios.append(make_grid_scenario(
        "e5_breakout_cd2_right_pocket", "e",
        open_cells=[(3, 7), (3, 6), (5, 8), (6, 8), (7, 8), (8, 8), (8, 7), (8, 6), (0, 0), (0, 1), (0, 2)],
        obstacles=[(4, 7), (1, 0)],
        pos=(3, 8), opp=(0, 3), has_bomb=True,
        note="A at (3,8) has 2 moves (3,7)->(3,6); BOMB(2) clears (4,8) opening col 8 south",
    ))
    scenarios.append(make_grid_scenario(
        "e6_breakout_cd2_midboard", "e",
        open_cells=[(5, 4), (6, 4), (4, 2), (4, 1), (4, 0), (3, 0), (2, 0), (1, 0), (0, 0), (8, 8), (7, 8), (6, 8)],
        obstacles=[(3, 4), (8, 7)],
        pos=(4, 4), opp=(5, 8), has_bomb=True,
        note="A at (4,4) has 2 moves S->S; BOMB(2) clears (4,3) opening W/N corridor",
    ))
    scenarios.append(make_grid_scenario(
        "e7_breakout_cd2_top_pocket", "e",
        open_cells=[(0, 3), (0, 2), (2, 4), (3, 4), (4, 4), (5, 4), (6, 4), (7, 4), (8, 0), (8, 1), (8, 2)],
        obstacles=[(1, 3), (7, 1)],
        pos=(0, 4), opp=(8, 3), has_bomb=True,
        note="A at (0,4) has 2 moves W->W; BOMB(2) clears (1,4)/(1,5) opening middle column",
    ))

    return scenarios


def eval_bot_on_scenarios(bot_spec: str, scenarios: list[Scenario] | None = None, verbose: bool = True) -> dict[str, Any]:
    if scenarios is None:
        scenarios = build_scenarios()
    mod = importlib.import_module(bot_spec)
    cat_total: dict[str, int] = {}
    cat_pass: dict[str, int] = {}
    total_pass = 0
    mistakes: list[tuple[str, str, str, list[str], str]] = []

    for sc in scenarios:
        cat_total[sc.category] = cat_total.get(sc.category, 0) + 1
        cat_pass.setdefault(sc.category, 0)

        si = StartInfo(
            match_id=f"sc-{sc.name}",
            resume_token="x",
            you="A",
            size=N,
            pos=sc.pos,
            opp_start=sc.opp,
            obstacles=sorted(sc.obstacles),
            turn_timeout_ms=3000,
            max_strikes=3,
        )
        ms = mod.setup_match(si, {})
        board = BoardState.from_start(size=N, you="A", pos=sc.pos, opp_start=sc.opp, obstacles=sorted(sc.obstacles))

        # Simulate realistic late-game board memory (all previously-seen trails on board except
        # test both fog-of-war-only and remembered-board-trails to diagnose cause accurately)
        vis = lambda c: abs(c[0] - sc.pos[0]) <= 2 and abs(c[1] - sc.pos[1]) <= 2
        vis_trails = [c for c in sc.trails if vis(c)]
        vis_opp = sc.opp if vis(sc.opp) else None

        # Pre-seed remembered trails on board (as accumulated during turns 1..t-1),
        # while keeping 5x5 fog-of-war on opp and current vision.
        board.trails.update(sc.trails)
        if isinstance(ms, dict) and "known_trails" in ms:
            ms["known_trails"].update(rc_tr[0] * N + rc_tr[1] for rc_tr in sc.trails)

        board.update_from_turn(
            t=sc.t, pos=sc.pos, opp=vis_opp, trails=vis_trails,
            pickup=sc.pickup, has_bomb=sc.has_bomb, placed=None, strikes=0,
        )
        st = TurnState(
            t=sc.t, pos=sc.pos, opp=vis_opp, trails=vis_trails,
            pickup=sc.pickup, has_bomb=sc.has_bomb, placed=None, strikes=0,
            deadline_ms=3000, board=board,
        )
        act = mod.on_turn(st, ms, {})
        chosen = f"BOMB:{act.cd}" if act.kind == "BOMB" else str(act.dir)
        ok = chosen in sc.best_actions
        if ok:
            total_pass += 1
            cat_pass[sc.category] += 1
        else:
            if sc.category == "d":
                cause = "search_depth / race"
            elif sc.category == "e":
                cause = "breakout_bomb_eval"
            elif vis_opp is None:
                cause = "evaluation + hidden_opp"
            else:
                cause = "evaluation (cell-count vs path/pocket)"
            mistakes.append((sc.name, sc.category, chosen, sc.best_actions, cause))

    if verbose:
        print(f"=== Scenario Suite for {bot_spec}: {total_pass}/{len(scenarios)} ({100.0 * total_pass / len(scenarios):.1f}%) ===", flush=True)
        for cat in sorted(cat_total):
            print(f"  Category ({cat}): {cat_pass[cat]}/{cat_total[cat]}", flush=True)
        if mistakes:
            print("  Mistakes:", flush=True)
            for name, cat, ch, best, cause in mistakes:
                print(f"    [{cat}] {name:30s}: chose {ch:7s}, best={best} -> cause: {cause}", flush=True)
    return {
        "passed": total_pass,
        "total": len(scenarios),
        "by_cat": {c: (cat_pass[c], cat_total[c]) for c in sorted(cat_total)},
        "mistakes": mistakes,
    }


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "play_v2"
    eval_bot_on_scenarios(target, verbose=True)
