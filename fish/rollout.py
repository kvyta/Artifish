"""Run many games in lock-step so neural players can be batched.

`players` for a game is a list of 6 entries; each is either a bot object
(RandomBot / HeuristicBot) or a string key naming a network in `nets`.
Only seats controlled by `learner_key` record training data.
"""
import random
import numpy as np
import torch

from .cards import relative_order, team_of
from .engine import Game, ASK, CLAIM
from .encode import encode_event, belief_target, decision_inputs

INP_KEYS = ["obs", "own", "rsizes", "type_mask", "target_mask", "card_mask", "set_mask"]


def stack_inputs(lst):
    return {k: torch.as_tensor(np.stack([d[k] for d in lst])) for k in INP_KEYS}


def to_engine_action(a, seat):
    order = relative_order(seat)
    if a[0] == 0:
        return (ASK, order[3 + int(a[1])], int(a[2]))
    s = int(a[3])
    return (CLAIM, s, {s * 6 + k: order[int(a[4 + k])] for k in range(6)})


class Traj:
    """Everything recorded for one (game, seat) controlled by the learner."""
    def __init__(self, seat):
        self.seat = seat
        self.G, self.S, self.Y = [], [], []          # per-event encoder data
        self.dec_t, self.H, self.inp, self.act, self.logp, self.value = [], [], [], [], [], []
        self.rew = []                                 # reward following each decision
        self.pending = 0.0                            # reward before the first decision (dropped)


def teacher_actions(net, H, inp, games_seats, threshold=0.8):
    """Belief-greedy teacher: heuristic rules on the network's own belief.
    Returns actions in the network's [10] format."""
    from .bots import HeuristicBot
    with torch.no_grad():
        blp = net.enc.belief_logp(H, inp["own"], inp["rsizes"]).exp().numpy()   # [B,54,6] rel
    out = np.zeros((len(games_seats), 10), dtype=np.int64)
    h = HeuristicBot(claim_threshold=threshold)
    for i, (game, seat) in enumerate(games_seats):
        order = relative_order(seat)
        probs = np.zeros_like(blp[i])
        for j, s_abs in enumerate(order):
            probs[:, s_abs] = blp[i][:, j]
        h.seat = seat
        conf, s, assign = h.best_claim(game, probs)
        asks = game.legal_asks()
        if conf >= threshold or not asks:
            out[i, 0] = 1
            out[i, 3] = s
            for k in range(6):
                out[i, 4 + k] = order.index(assign[s * 6 + k])
        else:
            t, c = max(asks, key=lambda tc: probs[tc[1], tc[0]])
            out[i, 1] = order.index(t) - 3
            out[i, 2] = c
    return out


def run_games(nets, players_list, learner_key=None, max_events=100, greedy=False,
              seed=None, record=True, teacher_key=None):
    rng = random.Random(seed)
    games = [Game(seed=rng.randrange(1 << 30), max_events=max_events) for _ in players_list]
    N = len(games)
    pairs = {k: [] for k in nets}                     # net key -> list of (game, seat)
    for gi, pl in enumerate(players_list):
        for seat, p in enumerate(pl):
            if isinstance(p, str):
                pairs[p].append((gi, seat))
            else:
                p.reset(seat, games[gi].hand(seat), games[gi].hand_sizes())
    pidx = {k: {pr: i for i, pr in enumerate(v)} for k, v in pairs.items()}
    hidden = {k: nets[k].enc.initial(len(v)) if v else None for k, v in pairs.items()}
    trajs = {}
    if record and learner_key is not None:
        trajs = {pr: Traj(pr[1]) for pr in pairs[learner_key]}

    def feed(k, items):
        """items: list of (pair, g, s).  Advance the hidden states of those pairs."""
        if not items:
            return
        idx = torch.tensor([pidx[k][pr] for pr, _, _ in items])
        g = torch.as_tensor(np.stack([x[1] for x in items]))
        s = torch.as_tensor(np.stack([x[2] for x in items]))
        with torch.no_grad():
            hidden[k][idx] = nets[k].enc.step(hidden[k][idx], g, s)

    def encode_for(gi, ev):
        game = games[gi]
        sizes = game.hand_sizes()
        for k, prs in pairs.items():
            items = []
            for pr in prs:
                if pr[0] != gi:
                    continue
                g, s = encode_event(ev, pr[1], sizes, game.hand(pr[1]), len(game.events),
                                    max_events, game.claimed)
                items.append((pr, g, s))
                if pr in trajs:
                    t = trajs[pr]
                    t.G.append(g); t.S.append(s); t.Y.append(belief_target(game.owner, pr[1]))
            yield k, items

    # start events
    for k in pairs:
        items = []
        for gi in range(N):
            for kk, it in encode_for(gi, None):
                if kk == k:
                    items += it
        feed(k, items)

    while True:
        live = [gi for gi in range(N) if not games[gi].done]
        if not live:
            break
        # 1. choose actions
        chosen = {}
        by_net = {k: [] for k in nets}
        for gi in live:
            p = players_list[gi][games[gi].current]
            if isinstance(p, str):
                by_net[p].append(gi)
            else:
                chosen[gi] = p.act(games[gi])
        for k, gis in by_net.items():
            if not gis:
                continue
            prs = [(gi, games[gi].current) for gi in gis]
            inps = [decision_inputs(games[gi], seat) for gi, seat in prs]
            inp = stack_inputs(inps)
            H = hidden[k][torch.tensor([pidx[k][pr] for pr in prs])].detach()
            with torch.no_grad():
                out = nets[k].evaluate(H, inp, greedy=greedy)
            acts = out["actions"].numpy()
            if k == teacher_key:          # imitation data: act (and record) as the teacher
                acts = teacher_actions(nets[k], H, inp, [(games[gi], seat) for gi, seat in prs])
            for i, (gi, seat) in enumerate(prs):
                chosen[gi] = to_engine_action(acts[i], seat)
                if (gi, seat) in trajs:
                    t = trajs[(gi, seat)]
                    t.dec_t.append(len(t.G))          # latent after this many events
                    t.H.append(H[i].numpy()); t.inp.append(inps[i]); t.act.append(acts[i])
                    t.logp.append(float(out["logp"][i])); t.value.append(float(out["value"][i]))
                    t.rew.append(0.0)
        # 2. apply, broadcast
        feeds = {k: [] for k in nets}
        for gi in live:
            game = games[gi]
            ev = game.step(chosen[gi])
            sizes = game.hand_sizes()
            for seat, p in enumerate(players_list[gi]):
                if not isinstance(p, str):
                    p.observe(ev, sizes, game.hand(seat))
            for k, it in encode_for(gi, ev):
                feeds[k] += it
            if ev["type"] == CLAIM:
                scoring = team_of(ev["claimer"]) if ev["success"] else 1 - team_of(ev["claimer"])
                for pr, t in trajs.items():
                    if pr[0] == gi:
                        r = 1.0 if team_of(t.seat) == scoring else -1.0
                        if t.rew:
                            t.rew[-1] += r
                        else:
                            t.pending += r
        for k in nets:
            feed(k, feeds[k])
    for (gi, seat), t in trajs.items():
        t.bonus = 1.0 if games[gi].winner() == team_of(seat) else -1.0
    return games, list(trajs.values())
