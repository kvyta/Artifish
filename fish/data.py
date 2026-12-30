"""Generate supervised belief-training data from bot games, and batch it."""
import random
import numpy as np
import torch

from .bots import HeuristicBot, RandomBot
from .engine import Game
from .encode import encode_event, belief_target
from .model import HAND_OFF, SIZE_OFF
from .cards import NUM_CARDS
from .tracker import Tracker


def random_lineup(rng):
    """Mixed-skill tables give the encoder varied asking styles to learn from."""
    out = []
    for k in range(6):
        r = rng.random()
        if r < 0.15:
            out.append(RandomBot(rng.randrange(1 << 30)))
        else:
            out.append(HeuristicBot(rng.randrange(1 << 30), epsilon=rng.choice([0.0, 0.1, 0.3]),
                                    claim_threshold=rng.choice([0.6, 0.8, 0.95])))
    return out


def gen_game(seed, max_events=100, lineup=None, keep_game=False, tracker_stats=None):
    """Play one bot game; return 6 sequences (one per seat): dict G,S,Y as numpy.
    If tracker_stats is a dict, a reference Tracker per seat is scored on the same targets."""
    rng = random.Random(seed)
    agents = lineup or random_lineup(rng)
    g = Game(seed=rng.randrange(1 << 30), max_events=max_events)
    sizes = g.hand_sizes()
    seqs = [{"G": [], "S": [], "Y": []} for _ in range(6)]

    trackers = None

    def rec(ev):
        nonlocal trackers
        sizes = g.hand_sizes()
        if tracker_stats is not None:
            if trackers is None:
                trackers = [Tracker(seat, g.hand(seat), sizes) for seat in range(6)]
            else:
                for seat in range(6):
                    trackers[seat].update(ev, sizes, g.hand(seat))
            for seat in range(6):
                P = trackers[seat].probs()
                own = set(g.hand(seat))
                for c in range(NUM_CARDS):
                    o = g.owner[c]
                    if o < 0 or c in own:
                        continue
                    p = P[c, o]
                    tracker_stats["nll"] = tracker_stats.get("nll", 0.0) - np.log(max(p, 1e-6))
                    tracker_stats["acc"] = tracker_stats.get("acc", 0.0) + float(np.argmax(P[c]) == o)
                    tracker_stats["n"] = tracker_stats.get("n", 0) + 1
        for seat in range(6):
            a, b = encode_event(ev, seat, sizes, g.hand(seat), len(g.events), max_events, g.claimed)
            seqs[seat]["G"].append(a); seqs[seat]["S"].append(b)
            seqs[seat]["Y"].append(belief_target(g.owner, seat))

    for s, a in enumerate(agents):
        a.reset(s, g.hand(s), sizes)
    rec(None)
    while not g.done:
        ev = g.step(agents[g.current].act(g))
        sizes = g.hand_sizes()
        for s, a in enumerate(agents):
            a.observe(ev, sizes, g.hand(s))
        rec(ev)
    out = [{"G": np.stack(q["G"]).astype(np.float16), "S": np.stack(q["S"]).astype(np.float16),
            "Y": np.stack(q["Y"]).astype(np.int8)} for q in seqs]
    return (out, g, agents) if keep_game else out


def batch_seqs(seqs):
    """Pad a list of sequences to [B,T,...] tensors + validity mask."""
    T = max(len(q["G"]) for q in seqs)
    B = len(seqs)
    G = np.zeros((B, T) + seqs[0]["G"].shape[1:], np.float32)
    S = np.zeros((B, T) + seqs[0]["S"].shape[1:], np.float32)
    Y = np.full((B, T, NUM_CARDS), -1, np.int64)
    M = np.zeros((B, T), np.float32)
    for i, q in enumerate(seqs):
        n = len(q["G"])
        G[i, :n], S[i, :n], Y[i, :n], M[i, :n] = q["G"], q["S"], q["Y"], 1
    return torch.as_tensor(G), torch.as_tensor(S), torch.as_tensor(Y), torch.as_tensor(M)


def belief_loss(enc, G, S, Y, M, Hs=None):
    """Cross-entropy of the belief head on cards whose location is NOT trivially known
    (live and not in my own hand).  Returns (loss, accuracy, n)."""
    if Hs is None:
        Hs = enc.run(G, S)
    own = G[..., HAND_OFF:HAND_OFF + NUM_CARDS]
    rsizes = G[..., SIZE_OFF:SIZE_OFF + 6]
    blp = enc.belief_logp(Hs, own, rsizes)                    # [B,T,54,6]
    valid = (Y >= 0) & (own == 0) & (M.unsqueeze(-1) > 0)
    tgt = Y.clamp(min=0)
    lp = blp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    n = valid.sum().clamp(min=1)
    loss = -(lp * valid).sum() / n
    acc = ((blp.argmax(-1) == tgt) & valid).sum().float() / n
    return loss, acc, n
