"""Protocol types, constants, and action constructors for AgentWars."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from .board import BoardState

BOARD_SIZE = 9
CENTRE: tuple[int, int] = (4, 4)

Coord = tuple[int, int]
Seat = Literal["A", "B"]
Direction = Literal["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
BombCountdown = Literal[2, 3, 4, 5]
Mode = Literal["practice", "tournament"]

DIRECTIONS: tuple[Direction, ...] = (
    "N",
    "NE",
    "E",
    "SE",
    "S",
    "SW",
    "W",
    "NW",
)

DIR_DELTAS: dict[Direction, tuple[int, int]] = {
    "N": (-1, 0),
    "NE": (-1, 1),
    "E": (0, 1),
    "SE": (1, 1),
    "S": (1, 0),
    "SW": (1, -1),
    "W": (0, -1),
    "NW": (-1, -1),
}

BOMB_COUNTDOWNS: tuple[int, ...] = (2, 3, 4, 5)


@dataclass(frozen=True, slots=True)
class Action:
    """Agent action for a single turn."""

    kind: Literal["MOVE", "BOMB"]
    dir: Direction | None = None
    cd: int | None = None

    def to_wire(self, turn: int) -> dict[str, Any]:
        """Serialize this action into an AgentWars WebSocket payload."""
        if self.kind == "MOVE":
            if self.dir not in DIR_DELTAS:
                raise ValueError(f"Invalid move direction: {self.dir!r}")
            return {"op": "act", "t": turn, "move": self.dir}
        if self.kind == "BOMB":
            if self.cd not in BOMB_COUNTDOWNS:
                raise ValueError(f"Invalid bomb countdown: {self.cd!r} (expected 2..5)")
            return {"op": "act", "t": turn, "act": "BOMB", "cd": self.cd}
        raise ValueError(f"Unknown action kind: {self.kind!r}")


def move(direction: Direction) -> Action:
    """Create a movement action in one of the 8 compass directions.

    Args:
        direction: One of ``"N"``, ``"NE"``, ``"E"``, ``"SE"``, ``"S"``,
            ``"SW"``, ``"W"``, or ``"NW"``.

    Notes:
        - Moving leaves a permanent trail on your previous tile.
        - You cannot move out of bounds (9x9 grid, ``0..8``), onto obstacles,
          onto permanent trails, or onto the opponent's current tile.
        - Stepping onto ``(4, 4)`` picks up the bomb if it is available.
    """
    if direction not in DIR_DELTAS:
        raise ValueError(f"Invalid direction {direction!r}; expected one of {DIRECTIONS}")
    return Action(kind="MOVE", dir=direction)


def place_bomb(countdown: int) -> Action:
    """Place a bomb on your current tile with a fuse of 2, 3, 4, or 5 turns.

    Args:
        countdown: Number of turns until detonation (``2``, ``3``, ``4``, or ``5``).

    Notes:
        - Placing a bomb consumes your turn (you stay in place and do not leave
          a trail on your current tile).
        - Requires ``state.has_bomb`` to be ``True``.
        - When the fuse reaches ``0``, the bomb detonates in a 3x3 blast centered
          on its tile, destroying trails, obstacles, and any agent inside
          (hitting both agents results in a draw).
    """
    if countdown not in BOMB_COUNTDOWNS:
        raise ValueError(f"Invalid countdown {countdown!r}; expected 2, 3, 4, or 5")
    return Action(kind="BOMB", cd=int(countdown))


@dataclass(frozen=True, slots=True)
class PlacedBomb:
    """Active placed bomb visible on the board."""

    pos: Coord
    pt: int
    cd: int | None = None


@dataclass(slots=True)
class StartInfo:
    """Match start payload received from the server."""

    match_id: str
    resume_token: str
    you: Seat
    size: int
    pos: Coord
    opp_start: Coord
    obstacles: list[Coord]
    turn_timeout_ms: int
    max_strikes: int
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(slots=True)
class TurnState:
    """Per-turn state delivered to `on_turn`."""

    t: int
    pos: Coord
    opp: Coord | None
    trails: list[Coord]
    pickup: bool
    has_bomb: bool
    placed: PlacedBomb | None
    strikes: int
    deadline_ms: int
    board: BoardState
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(slots=True)
class EndInfo:
    """Match end payload delivered to `on_match_end`."""

    winner: Seat | None
    reason: str
    t: int
    you: Seat | None = None
    final_board: dict[str, Any] | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def is_win(self) -> bool:
        return self.you is not None and self.winner == self.you

    @property
    def is_draw(self) -> bool:
        return self.winner is None


@dataclass(slots=True)
class AgentConfig:
    """Top-level configuration for `run_agent`."""

    server_url: str = "ws://localhost:8080/ws/agent"
    mode: Mode = "tournament"
    team_name: str = "MyPythonAgent"
    team_token: str = ""
    viewer_port: int = 3000

    @classmethod
    def from_env(cls) -> AgentConfig:
        """Build an `AgentConfig` from environment variables with defaults."""
        mode_raw = os.getenv("MODE", "tournament").strip().lower()
        mode: Mode = "practice" if mode_raw == "practice" else "tournament"
        try:
            viewer_port = int(os.getenv("VIEWER_PORT", "3000"))
        except ValueError:
            viewer_port = 3000

        return cls(
            server_url=os.getenv("SERVER_URL", "ws://localhost:8080/ws/agent"),
            mode=mode,
            team_name=os.getenv("TEAM_NAME", "MyPythonAgent"),
            team_token=os.getenv("TEAM_TOKEN", ""),
            viewer_port=viewer_port,
        )
