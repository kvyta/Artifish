"""Fish game engine.

Rule decisions (where the spoken rules leave a gap):
  * Seats 0..5 alternate teams (0,2,4 vs 1,3,5).
  * Not turn-based: a failed ask passes the turn to the player who was asked
    (who must have cards, since empty-handed players cannot be asked).
  * Ask fails -> turn passes to the player who was asked.
  * Claim (right or wrong) -> the set is discarded and its true locations are public
    (everyone sees who discards what).  The claimer keeps the turn if they still hold
    cards, otherwise it passes to a teammate with cards, otherwise to an opponent.
  * The claimer must hold at least one card of the set.
  * After `max_events` (default 100) events, or when no opponent has cards, the player to move
    must claim (asks become illegal).  This guarantees the game ends.
"""
import random
import numpy as np

from .cards import NUM_CARDS, NUM_SETS, card_set, set_cards, team_of

ASK, CLAIM = 0, 1


class Game:
    def __init__(self, seed=None, max_events=100, start_player=None):
        self.rng = random.Random(seed)
        deck = list(range(NUM_CARDS))
        self.rng.shuffle(deck)
        self.owner = np.full(NUM_CARDS, -1, dtype=np.int64)
        for i, c in enumerate(deck):
            self.owner[c] = i % 6
        self.claimed = [-1] * NUM_SETS          # team that scored the set, -1 = live
        self.scores = [0, 0]
        self.current = self.rng.randrange(6) if start_player is None else start_player
        self.max_events = max_events
        self.events = []                        # public log
        self.done = False

    # ------------------------------------------------------------------ queries
    def hand(self, seat):
        return [int(c) for c in np.nonzero(self.owner == seat)[0]]

    def hand_sizes(self):
        return [int((self.owner == s).sum()) for s in range(6)]

    def holds_set(self, seat, s):
        return bool((self.owner[s * 6:(s + 1) * 6] == seat).any())

    def forced_claim(self):
        if len(self.events) >= self.max_events:
            return True
        sizes = self.hand_sizes()
        return not any(sizes[o] > 0 for o in range(6) if team_of(o) != team_of(self.current))

    def legal_asks(self, seat=None):
        seat = self.current if seat is None else seat
        if self.forced_claim():
            return []
        sizes = self.hand_sizes()
        targets = [o for o in range(6) if team_of(o) != team_of(seat) and sizes[o] > 0]
        cards = [c for c in range(NUM_CARDS)
                 if self.owner[c] != seat and self.owner[c] != -1 and self.holds_set(seat, card_set(c))]
        return [(t, c) for t in targets for c in cards]

    def claimable_sets(self, seat=None):
        seat = self.current if seat is None else seat
        return [s for s in range(NUM_SETS) if self.claimed[s] == -1 and self.holds_set(seat, s)]

    # ------------------------------------------------------------------ actions
    def ask(self, target, card):
        a = self.current
        assert not self.done
        assert not self.forced_claim(), "asks are not allowed now"
        assert team_of(target) != team_of(a), "must ask an opponent"
        assert self.owner[card] != a, "cannot ask for a card you hold"
        assert self.owner[card] != -1, "card already discarded"
        assert self.holds_set(a, card_set(card)), "must hold a card of that set"
        assert self.hand_sizes()[target] > 0, "target has no cards"
        success = bool(self.owner[card] == target)
        if success:
            self.owner[card] = a
        else:
            self.current = target
        ev = {"type": ASK, "asker": a, "target": target, "card": card, "success": success}
        self.events.append(ev)
        return ev

    def claim(self, s, assignment):
        """assignment: dict card -> seat (must be on the claimer's team)."""
        a = self.current
        assert not self.done
        assert self.claimed[s] == -1 and self.holds_set(a, s)
        assert set(assignment) == set(set_cards(s))
        assert all(team_of(p) == team_of(a) for p in assignment.values())
        true_owner = {c: int(self.owner[c]) for c in set_cards(s)}
        success = all(true_owner[c] == assignment[c] for c in set_cards(s))
        team = team_of(a) if success else 1 - team_of(a)
        self.claimed[s] = team
        self.scores[team] += 1
        for c in set_cards(s):
            self.owner[c] = -1
        ev = {"type": CLAIM, "claimer": a, "set": s, "assignment": dict(assignment),
              "owners": true_owner, "success": success}
        self.events.append(ev)
        if all(t != -1 for t in self.claimed):
            self.done = True
        else:
            self._pass_turn_after_claim()
        return ev

    def _pass_turn_after_claim(self):
        sizes = self.hand_sizes()
        a = self.current
        if sizes[a] > 0:
            return
        for k in (2, 4, 1, 3, 5):               # teammates first, then opponents
            if sizes[(a + k) % 6] > 0:
                self.current = (a + k) % 6
                return

    def step(self, action):
        if action[0] == ASK:
            return self.ask(action[1], action[2])
        return self.claim(action[1], action[2])

    def winner(self):
        return 0 if self.scores[0] > self.scores[1] else 1
