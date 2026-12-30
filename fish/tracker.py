"""Hand-coded card tracker: exact logical deduction + a Sinkhorn probability estimate.

This is what a perfect-memory human does.  It is used (a) by the heuristic bot,
(b) as a reference point for how good the learned belief is.
It only consumes public information plus the owner's own hand.
"""
import numpy as np

from .cards import NUM_CARDS, NUM_SETS, card_set, set_cards
from .engine import ASK


class Tracker:
    def __init__(self, seat, hand, sizes):
        self.seat = seat
        self.possible = np.ones((NUM_CARDS, 6), dtype=bool)
        self.possible[:, seat] = False
        for c in hand:
            self.possible[c, :] = False
            self.possible[c, seat] = True
        self.live = np.ones(NUM_CARDS, dtype=bool)
        self.has_set = np.zeros((6, NUM_SETS), dtype=bool)   # known to hold >=1 of the set
        self.sizes = list(sizes)
        self._propagate()

    # --------------------------------------------------------------- updates
    def update(self, ev, sizes, own_hand=None):
        self.sizes = list(sizes)
        if ev["type"] == ASK:
            a, t, c = ev["asker"], ev["target"], ev["card"]
            s = card_set(c)
            if ev["success"]:
                self.possible[c, :] = False
                self.possible[c, a] = True
                self.has_set[t, s] = False      # they may have had only that one
            else:
                self.possible[c, a] = False
                self.possible[c, t] = False
            self.has_set[a, s] = True
        else:
            for c in set_cards(ev["set"]):
                self.possible[c, :] = False
                self.live[c] = False
            self.has_set[:, ev["set"]] = False
        if own_hand is not None:                 # own hand is always exactly known
            mine = np.zeros(NUM_CARDS, dtype=bool)
            mine[list(own_hand)] = True
            self.possible[mine, :] = False
            self.possible[mine, self.seat] = True
            self.possible[~mine, self.seat] = False
        self._propagate()

    def _propagate(self):
        P = self.possible
        for _ in range(50):
            before = P.copy()
            for j in range(6):
                if self.sizes[j] == 0:
                    P[:, j] = False
            known = P.sum(1) == 1
            for j in range(6):
                kj = known & P[:, j]
                cand = P[:, j]
                if kj.sum() == self.sizes[j]:            # all of j's cards are known
                    P[cand & ~kj, j] = False
                elif cand.sum() == self.sizes[j]:        # j must hold every candidate
                    idx = np.nonzero(cand)[0]
                    P[idx, :] = False
                    P[idx, j] = True
            for j in range(6):
                for s in range(NUM_SETS):
                    if not self.has_set[j, s]:
                        continue
                    sl = slice(s * 6, s * 6 + 6)
                    if (known[sl] & P[sl, j]).any():
                        continue
                    cand = np.nonzero(P[sl, j])[0]
                    if len(cand) == 1:
                        c = s * 6 + cand[0]
                        P[c, :] = False
                        P[c, j] = True
                    elif len(cand) == 0:                  # stale flag
                        self.has_set[j, s] = False
            if (P == before).all():
                break

    # --------------------------------------------------------------- queries
    def known_owner(self, c):
        nz = np.nonzero(self.possible[c])[0]
        return int(nz[0]) if len(nz) == 1 else -1

    def probs(self, iters=30):
        """Approximate P(card c held by seat j) via Sinkhorn balancing:
        rows (live unknown cards) sum to 1, columns sum to each seat's free slots."""
        P = self.possible.astype(np.float64)
        known = P.sum(1) == 1
        out = P.copy()
        unknown = np.nonzero(self.live & ~known)[0]
        if len(unknown) == 0:
            return out
        W = P[unknown].copy()
        for j in range(6):                       # "holds something in this set" boost
            for s in np.nonzero(self.has_set[j])[0]:
                m = (unknown // 6) == s
                W[m, j] *= 3.0
        free = np.array([self.sizes[j] - (known & (P[:, j] > 0)).sum() for j in range(6)], dtype=np.float64)
        free = np.maximum(free, 1e-9)
        for _ in range(iters):
            W /= W.sum(1, keepdims=True) + 1e-12
            col = W.sum(0)
            W *= np.where(col > 0, free / (col + 1e-12), 0.0)[None, :]
        W /= W.sum(1, keepdims=True) + 1e-12
        out[unknown] = W
        return out
