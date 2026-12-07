"""Local Isolation Arena simulator (follows the organizers' PDF rules)."""
import random
import sys
import importlib
from client import move, place_bomb, TurnState, StartInfo
from client.board import BoardState
from client.types import DIR_DELTAS, PlacedBomb

N = 9
CENTRE = (4, 4)


def nbrs(c):
    return [(c[0] + dr, c[1] + dc) for dr, dc in DIR_DELTAS.values()
            if 0 <= c[0] + dr < N and 0 <= c[1] + dc < N]


def zone(p):
    return {(p[0] + dr, p[1] + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
            if 0 <= p[0] + dr < N and 0 <= p[1] + dc < N}


class Game:
    def __init__(self, bots, rng):
        self.rng = rng
        self.bots = bots  # dict seat -> module-like with setup_match,on_turn
        self.pos = {"A": (4, 3), "B": (4, 5)}
        k = rng.choice([1, 2, 3])
        obs = set()
        free = [c for c in [(r, c) for r in range(N) for c in range(N)]
                if c != CENTRE and c not in self.pos.values()
                and all(c != n for p in self.pos.values() for n in nbrs(p) if False)]
        while len(obs) < 2 * k:
            c = rng.choice(free)
            m = (8 - c[0], 8 - c[1])
            if c == m or c in self.pos.values() or m in self.pos.values():
                continue
            obs.add(c)
            obs.add(m)
        self.obstacles = obs
        self.trails = set()
        self.has_bomb = {"A": False, "B": False}
        self.appear = rng.randint(3, 12)
        self.pickup = False
        self.destroyed = False
        self.placed = None  # (pos, pt, cd, owner)
        self.boards = {}
        self.ms = {}
        self.ts = {"matches": 0, "wins": 0, "draws": 0, "losses": 0}
        for s in "AB":
            o = "B" if s == "A" else "A"
            si = StartInfo(match_id="sim", resume_token="x", you=s, size=N,
                           pos=self.pos[s], opp_start=self.pos[o],
                           obstacles=sorted(self.obstacles),
                           turn_timeout_ms=3000, max_strikes=3)
            self.boards[s] = BoardState.from_start(size=N, you=s, pos=self.pos[s],
                                                   opp_start=self.pos[o],
                                                   obstacles=sorted(self.obstacles))
            self.ms[s] = bots[s].setup_match(si, {})

    def blocked_for_move(self):
        b = set(self.obstacles) | set(self.trails)
        if self.placed:
            b.add(self.placed[0])
        return b

    def legal(self, s):
        o = "B" if s == "A" else "A"
        bl = self.blocked_for_move()
        return [n for n in nbrs(self.pos[s]) if n not in bl and n != self.pos[o]]

    def state_for(self, s, t):
        o = "B" if s == "A" else "A"
        me = self.pos[s]
        vis = lambda c: abs(c[0] - me[0]) <= 2 and abs(c[1] - me[1]) <= 2
        trails = [c for c in self.trails if vis(c)]
        opp = self.pos[o] if vis(self.pos[o]) else None
        placed = None
        if self.placed:
            pp, pt, cd, owner = self.placed
            placed = PlacedBomb(pos=pp, pt=pt, cd=cd if owner == s else None)
        board = self.boards[s]
        board.update_from_turn(t=t, pos=me, opp=opp, trails=trails,
                               pickup=self.pickup, has_bomb=self.has_bomb[s],
                               placed=placed, strikes=0)
        return TurnState(t=t, pos=me, opp=opp, trails=trails, pickup=self.pickup,
                         has_bomb=self.has_bomb[s], placed=placed, strikes=0,
                         deadline_ms=3000, board=board)

    def play(self, max_turns=200):
        for t in range(1, max_turns):
            # 1 start: bomb appears
            if (not self.pickup and not self.destroyed and not self.has_bomb["A"]
                    and not self.has_bomb["B"] and t >= self.appear and t <= 12
                    and CENTRE not in self.pos.values()):
                self.trails.discard(CENTRE)
                self.pickup = True
            la, lb = self.legal("A"), self.legal("B")
            if not la and not lb:
                return None, "both stuck", t
            if not la:
                return "B", "A stuck", t
            if not lb:
                return "A", "B stuck", t
            acts = {}
            for s in "AB":
                st = self.state_for(s, t)
                try:
                    a = self.bots[s].on_turn(st, self.ms[s], {})
                except Exception as e:
                    a = None
                    print("BOT EXC", s, e)
                legal = self.legal(s)
                ok = False
                if a is not None:
                    if a.kind == "MOVE":
                        dr, dc = DIR_DELTAS[a.dir]
                        tgt = (self.pos[s][0] + dr, self.pos[s][1] + dc)
                        ok = tgt in legal
                        if ok:
                            acts[s] = ("M", tgt)
                    elif a.kind == "BOMB":
                        ok = self.has_bomb[s] and self.placed is None
                        if ok:
                            acts[s] = ("P", a.cd)
                if not ok:
                    acts[s] = ("M", self.rng.choice(legal))
                    self.invalid = getattr(self, "invalid", 0) + 1
            # 3 move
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
            # 4 place
            for s, a in acts.items():
                if a[0] == "P":
                    self.placed = (self.pos[s], t, a[1], s)
                    self.has_bomb[s] = False
            # 5 blast
            if self.placed and t == self.placed[1] + self.placed[2]:
                z = zone(self.placed[0])
                self.trails -= z
                dead = [s for s in "AB" if self.pos[s] in z]
                self.placed = None
                if len(dead) == 2:
                    return None, "double blast", t
                if dead:
                    return ("B" if dead[0] == "A" else "A"), "blast", t
        return None, "timeout", max_turns


class Mod:
    def __init__(self, setup, turn):
        self.setup_match = setup
        self.on_turn = turn


def random_bot():
    def setup(start, ts):
        return {"rng": random.Random()}

    def turn(state, ms, ts):
        legal = state.board.legal_moves()
        if state.placed:
            bp = state.placed.pos
            legal = [d for d in legal if state.board.simulate_move(d) != bp] or legal
        return move(ms["rng"].choice(legal)) if legal else move("N")
    return Mod(setup, turn)


def greedy_bot():
    """Flood-fill only: pick move with most reachable squares."""
    from collections import deque

    def setup(start, ts):
        return {"rng": random.Random()}

    def turn(state, ms, ts):
        b = state.board
        legal = b.legal_moves()
        if state.placed:
            bp = state.placed.pos
            legal = [d for d in legal if b.simulate_move(d) != bp] or legal
        if not legal:
            return move("N")
        blocked = set(b.obstacles) | set(b.trails) | {state.pos}
        if state.placed:
            blocked.add(state.placed.pos)
        best = None
        for d in legal:
            c = b.simulate_move(d)
            seen = {c}
            dq = deque([c])
            while dq:
                x = dq.popleft()
                for n in nbrs(x):
                    if n not in seen and n not in blocked:
                        seen.add(n)
                        dq.append(n)
            v = len(seen) + ms["rng"].random() * 0.1
            if best is None or v > best[0]:
                best = (v, d)
        return move(best[1])
    return Mod(setup, turn)


def run(modA, modB, n, seed=0):
    rng = random.Random(seed)
    res = {"A": 0, "B": 0, "draw": 0}
    reasons = {}
    turns = 0
    for i in range(n):
        g = Game({"A": modA, "B": modB}, rng)
        w, why, t = g.play()
        res[w if w else "draw"] += 1
        reasons[why] = reasons.get(why, 0) + 1
        turns += t
        if getattr(g, "invalid", 0):
            print("invalid actions in game", i, g.invalid)
    return res, reasons, turns / n


if __name__ == "__main__":
    mod = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "play_new")
    new = Mod(mod.setup_match, mod.on_turn)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    for name, opp in (("random", random_bot()), ("greedy", greedy_bot())):
        r1 = run(new, opp, n, 1)
        r2 = run(opp, new, n, 2)
        wins = r1[0]["A"] + r2[0]["B"]
        losses = r1[0]["B"] + r2[0]["A"]
        draws = r1[0]["draw"] + r2[0]["draw"]
        print(f"new vs {name}: W{wins} D{draws} L{losses} of {2*n}")
        print("   reasons:", r1[1], r2[1])
