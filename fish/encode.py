"""Turn public events into tensors from ONE player's point of view.

Seats are always re-indexed relative to the viewer:
    0 = me, 1-2 = teammates, 3-5 = opponents
so a single network can play every seat.

Each event becomes
    g : global features  [G_DIM]       (what happened, my hand, hand sizes)
    s : per-slot features [6, S_DIM]   (this player's role in the event)
"""
import numpy as np

from .cards import NUM_CARDS, NUM_SETS, card_set, relative_order, to_relative, set_cards
from .engine import ASK

START, ASK_EV, CLAIM_EV = 0, 1, 2
G_DIM = 3 + NUM_CARDS + 1 + 1 + NUM_SETS + NUM_CARDS + 6 + 1 + NUM_SETS   # 138
S_DIM = 1 + 1 + 6 + 1 + 6 + 1                                              # 16


def encode_event(ev, seat, sizes, hand, n_events, max_events, claimed):
    """ev=None encodes the game-start event.  sizes/hand/claimed are AFTER the event."""
    rel = to_relative(seat)
    order = relative_order(seat)
    g = np.zeros(G_DIM, dtype=np.float32)
    s = np.zeros((6, S_DIM), dtype=np.float32)
    o = 0
    if ev is None:
        g[START] = 1
    elif ev["type"] == ASK:
        g[ASK_EV] = 1
        g[3 + ev["card"]] = 1
        g[3 + NUM_CARDS] = float(ev["success"])
        g[3 + NUM_CARDS + 2 + card_set(ev["card"])] = 1
        s[rel[ev["asker"]], 0] = 1
        s[rel[ev["target"]], 1] = 1
    else:
        g[CLAIM_EV] = 1
        g[3 + NUM_CARDS] = float(ev["success"])
        g[3 + NUM_CARDS + 1] = 1.0                       # "a set was discarded"
        g[3 + NUM_CARDS + 2 + ev["set"]] = 1
        s[rel[ev["claimer"]], 0] = 1
        for k, c in enumerate(set_cards(ev["set"])):
            s[rel[ev["owners"][c]], 2 + k] = 1           # who actually discarded what
    o = 3 + NUM_CARDS + 2 + NUM_SETS
    g[o + np.asarray(hand, dtype=np.int64)] = 1          # my hand after the event
    o += NUM_CARDS
    for j in range(6):
        g[o + j] = sizes[order[j]] / 9.0
        s[j, 8] = sizes[order[j]] / 9.0
        s[j, 9 + j] = 1                                   # slot identity
    o += 6
    g[o] = n_events / max_events
    o += 1
    g[o + np.nonzero(np.asarray(claimed) != -1)[0]] = 1
    s[:, 15] = n_events / max_events
    return g, s


def belief_target(owner, seat):
    """[54] relative holder of every card, -1 if discarded."""
    rel = to_relative(seat)
    return np.array([rel[o] if o >= 0 else -1 for o in owner], dtype=np.int64)


def decision_inputs(game, seat):
    """Extra (non-memory) inputs and legal-action masks for the player to move."""
    order = relative_order(seat)
    sizes = game.hand_sizes()
    hand = game.hand(seat)
    own = np.zeros(NUM_CARDS, dtype=np.float32)
    own[hand] = 1
    rsizes = np.array([sizes[order[j]] for j in range(6)], dtype=np.float32)
    live_sets = np.array([1.0 if c == -1 else 0.0 for c in game.claimed], dtype=np.float32)
    forced = float(game.forced_claim())
    held_sets = np.array([1.0 if (live_sets[s] and own[s * 6:s * 6 + 6].any()) else 0.0
                          for s in range(NUM_SETS)], dtype=np.float32)
    live_cards = (game.owner >= 0)
    card_mask = (live_cards & (own == 0) & np.repeat(held_sets > 0, 6)).astype(np.float32)
    target_mask = (rsizes[3:] > 0).astype(np.float32)
    can_ask = (not forced) and card_mask.any() and target_mask.any()
    type_mask = np.array([1.0 if can_ask else 0.0, 1.0], dtype=np.float32)
    if not can_ask:
        card_mask[:] = 0
        target_mask[:] = 0
    left = game.max_events - len(game.events)          # moves until forced claims
    clock = [len(game.events) / game.max_events, float(np.clip(1 - left / 10, 0, 1)), float(left == 1)]
    obs = np.concatenate([own, rsizes / 9.0, live_sets, [forced], clock]).astype(np.float32)
    return {
        "obs": obs,                       # [54+6+9+1+3 = 73]
        "own": own,                       # [54]
        "rsizes": rsizes,                 # [6]
        "type_mask": type_mask,           # [2]  ask / claim
        "target_mask": target_mask,       # [3]  opponents rel 3,4,5
        "card_mask": card_mask,           # [54]
        "set_mask": held_sets,            # [9]
    }


OBS_DIM = NUM_CARDS + 6 + NUM_SETS + 1 + 3
