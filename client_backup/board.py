"""9x9 board memory, 5x5 fog-of-war synchronization, and move validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .types import (
    BOARD_SIZE,
    DIR_DELTAS,
    DIRECTIONS,
    Coord,
    Direction,
    PlacedBomb,
    Seat,
)


def to_coord(value: Iterable[int]) -> Coord:
    """Convert a 2-element sequence into an integer `(row, col)` tuple."""
    r, c = value
    return (int(r), int(c))


@dataclass(slots=True)
class BoardState:
    """Client-side 9x9 board memory synchronized with 5x5 fog-of-war turns."""

    size: int = BOARD_SIZE
    you: Seat = "A"
    pos: Coord = (0, 0)
    opp: Coord | None = None
    opp_last_seen: Coord | None = None
    obstacles: set[Coord] = field(default_factory=set)
    trails: set[Coord] = field(default_factory=set)
    visited_vision: set[Coord] = field(default_factory=set)
    pickup: bool = False
    has_bomb: bool = False
    placed: PlacedBomb | None = None
    turn: int = 0
    strikes: int = 0

    @classmethod
    def from_start(
        cls,
        *,
        size: int,
        you: Seat,
        pos: Coord,
        opp_start: Coord,
        obstacles: Iterable[Coord],
    ) -> BoardState:
        """Initialize board memory from a `start` message."""
        board = cls(
            size=size,
            you=you,
            pos=pos,
            opp=None,
            opp_last_seen=opp_start,
            obstacles={to_coord(c) for c in obstacles},
        )
        board.mark_vision(pos)
        return board

    def in_bounds(self, row: int, col: int) -> bool:
        """Return True if `(row, col)` is within the `0..size-1` grid."""
        return 0 <= row < self.size and 0 <= col < self.size

    def in_vision(self, row: int, col: int, center: Coord | None = None) -> bool:
        """Return True if `(row, col)` is inside the 5x5 fog-of-war window."""
        cr, cc = center if center is not None else self.pos
        return abs(row - cr) <= 2 and abs(col - cc) <= 2

    def mark_vision(self, center: Coord) -> None:
        """Record all in-bounds cells in the 5x5 window around `center`."""
        cr, cc = center
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                r, c = cr + dr, cc + dc
                if self.in_bounds(r, c):
                    self.visited_vision.add((r, c))

    def update_from_turn(
        self,
        *,
        t: int,
        pos: Coord,
        opp: Coord | None,
        trails: Iterable[Coord],
        pickup: bool,
        has_bomb: bool,
        placed: PlacedBomb | None,
        strikes: int,
    ) -> None:
        """Sync 9x9 memory with a 5x5 fog-of-war `turn` payload.

        Every cell in the current 5x5 vision window is reconciled with `trails`
        so that bomb-cleared trails inside vision are removed from memory.
        """
        self.turn = t
        self.pos = pos
        self.opp = opp
        if opp is not None:
            self.opp_last_seen = opp
        self.pickup = pickup
        self.has_bomb = has_bomb
        self.placed = placed
        self.strikes = strikes

        visible_trails = {to_coord(c) for c in trails}
        cr, cc = pos
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                r, c = cr + dr, cc + dc
                if not self.in_bounds(r, c):
                    continue
                coord = (r, c)
                self.visited_vision.add(coord)
                if coord in visible_trails:
                    self.trails.add(coord)
                else:
                    self.trails.discard(coord)

        # Ensure any reported trail coordinate is retained even if outside expectations.
        self.trails.update(visible_trails)

    def simulate_move(
        self, direction: Direction, pos: Coord | None = None
    ) -> Coord | None:
        """Return destination `(row, col)` if `direction` is legal, else `None`."""
        return simulate_move(self, direction, pos=pos)

    def is_legal_move(
        self, direction: Direction, pos: Coord | None = None
    ) -> bool:
        """Return True if moving in `direction` from `pos` is legal."""
        return is_legal_move(self, direction, pos=pos)

    def legal_moves(self, pos: Coord | None = None) -> list[Direction]:
        """Return all legal movement directions from `pos` (defaults to `self.pos`)."""
        return compute_legal_moves(self, pos=pos)


def simulate_move(
    board: BoardState, direction: Direction, pos: Coord | None = None
) -> Coord | None:
    """Return `(row, col)` after moving `direction` if legal, otherwise `None`."""
    delta = DIR_DELTAS.get(direction)
    if delta is None:
        return None
    r, c = pos if pos is not None else board.pos
    nr, nc = r + delta[0], c + delta[1]
    if not board.in_bounds(nr, nc):
        return None
    target = (nr, nc)
    if target in board.obstacles:
        return None
    if target in board.trails:
        return None
    if board.opp is not None and target == board.opp:
        return None
    return target


def is_legal_move(
    board: BoardState, direction: Direction, pos: Coord | None = None
) -> bool:
    """Return True if `direction` from `pos` (or `board.pos`) is legal."""
    return simulate_move(board, direction, pos=pos) is not None


def compute_legal_moves(
    board: BoardState, pos: Coord | None = None
) -> list[Direction]:
    """Return all legal directions from `pos` (or `board.pos`)."""
    return [d for d in DIRECTIONS if is_legal_move(board, d, pos=pos)]
