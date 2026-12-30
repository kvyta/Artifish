"""Non-learned players: RandomBot and HeuristicBot (tracker + greedy policy).

Agent interface (shared with the neural agent):
    reset(seat, hand, sizes)       new game
    observe(event, sizes, hand)    called for every public event (hand = own hand after it)
    act(game) -> action            only reads own hand / legal moves from `game`
"""
import random
import numpy as np

from .cards import set_cards, team_of
from .engine import ASK, CLAIM
from .tracker import Tracker


class RandomBot:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def reset(self, seat, hand, sizes):
        self.seat = seat

    def observe(self, ev, sizes, hand):
        pass

    def act(self, game):
        asks = game.legal_asks()
        if asks and self.rng.random() < 0.9:
            t, c = self.rng.choice(asks)
            return (ASK, t, c)
        s = self.rng.choice(game.claimable_sets())
        mates = [p for p in range(6) if team_of(p) == team_of(self.seat)]
        hand = set(game.hand(self.seat))
        assign = {c: (self.seat if c in hand else self.rng.choice([m for m in mates if m != self.seat]))
                  for c in set_cards(s)}
        return (CLAIM, s, assign)


class HeuristicBot:
    """Perfect memory + logical deduction.  Claims only when certain (or forced);
    otherwise asks the (target, card) pair with the highest estimated probability.
    `epsilon` adds random asks, used to diversify training data."""

    def __init__(self, seed=None, epsilon=0.0, claim_threshold=0.8):
        self.rng = random.Random(seed)
        self.epsilon = epsilon
        self.claim_threshold = claim_threshold

    def reset(self, seat, hand, sizes):
        self.seat = seat
        self.tracker = Tracker(seat, hand, sizes)

    def observe(self, ev, sizes, hand):
        self.tracker.update(ev, sizes, hand)

    def best_claim(self, game, probs):
        mates = [p for p in range(6) if team_of(p) == team_of(self.seat)]
        best = None
        for s in game.claimable_sets():
            assign, conf = {}, 1.0
            for c in set_cards(s):
                p = probs[c, mates].copy()
                if probs[c, self.seat] < 1:          # not mine -> never assign to myself
                    p[mates.index(self.seat)] = -1
                k = int(np.argmax(p))
                assign[c] = mates[k]
                conf *= float(p[k])
            if best is None or conf > best[0]:
                best = (conf, s, assign)
        return best

    def act(self, game):
        probs = self.tracker.probs()
        conf, s, assign = self.best_claim(game, probs)
        asks = game.legal_asks()
        if conf >= self.claim_threshold or not asks:
            return (CLAIM, s, assign)
        if self.rng.random() < self.epsilon:
            t, c = self.rng.choice(asks)
            return (ASK, t, c)
        scores = np.array([probs[c, t] for t, c in asks]) + 1e-6 * np.array(
            [self.rng.random() for _ in asks])
        t, c = asks[int(np.argmax(scores))]
        return (ASK, t, c)


def play_game(agents, seed=None, max_events=100, verbose=False):
    """Run one game with 6 agent objects (index = seat).  Returns the Game."""
    from .engine import Game
    from .cards import CARD_NAMES, SET_NAMES
    g = Game(seed=seed, max_events=max_events)
    sizes = g.hand_sizes()
    for s, a in enumerate(agents):
        a.reset(s, g.hand(s), sizes)
    while not g.done:
        ev = g.step(agents[g.current].act(g))
        sizes = g.hand_sizes()
        for s, a in enumerate(agents):
            a.observe(ev, sizes, g.hand(s))
        if verbose:
            if ev["type"] == ASK:
                print(f"P{ev['asker']} asks P{ev['target']} for {CARD_NAMES[ev['card']]}: "
                      f"{'yes' if ev['success'] else 'no'}")
            else:
                print(f"P{ev['claimer']} claims {SET_NAMES[ev['set']]}: "
                      f"{'correct' if ev['success'] else 'WRONG'}  score {g.scores}")
    return g
