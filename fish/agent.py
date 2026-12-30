"""NeuralAgent: wraps a FishNet so it plays one seat with the same interface as the bots."""
import numpy as np
import torch

from .encode import encode_event, decision_inputs
from .rollout import stack_inputs, to_engine_action
from .cards import relative_order


class NeuralAgent:
    def __init__(self, net, greedy=True, max_events=100):
        self.net = net.eval()
        self.greedy = greedy
        self.max_events = max_events

    def _feed(self, ev, sizes, hand, n_events, claimed):
        g, s = encode_event(ev, self.seat, sizes, hand, n_events, self.max_events, claimed)
        with torch.no_grad():
            self.H = self.net.enc.step(self.H, torch.as_tensor(g)[None], torch.as_tensor(s)[None])

    def reset(self, seat, hand, sizes):
        self.seat = seat
        self.n = 0
        self.claimed = [-1] * 9
        self.H = self.net.enc.initial(1)
        self._feed(None, sizes, hand, 0, self.claimed)

    def observe(self, ev, sizes, hand):
        self.n += 1
        if ev["type"] == 1:
            self.claimed[ev["set"]] = 0
        self._feed(ev, sizes, hand, self.n, self.claimed)

    def act(self, game):
        inp = stack_inputs([decision_inputs(game, self.seat)])
        with torch.no_grad():
            out = self.net.evaluate(self.H, inp, greedy=self.greedy)
        return to_engine_action(out["actions"][0].numpy(), self.seat)

    def belief(self, game):
        """[54,6] P(card held by ABSOLUTE seat) according to this agent's latent."""
        inp = decision_inputs(game, self.seat)
        with torch.no_grad():
            blp = self.net.enc.belief_logp(self.H, torch.as_tensor(inp["own"])[None],
                                           torch.as_tensor(inp["rsizes"])[None])[0].exp().numpy()
        out = np.zeros_like(blp)
        for j, s in enumerate(relative_order(self.seat)):
            out[:, s] = blp[:, j]
        return out


class BeliefGreedyAgent(NeuralAgent):
    """Ablation: the heuristic bot's simple rules, but driven by the NETWORK's belief
    instead of the hand-coded tracker.  (Ask the most likely card; claim when the
    estimated chance of a correct claim >= threshold, or when forced.)"""

    def __init__(self, net, claim_threshold=0.8, **kw):
        super().__init__(net, **kw)
        from .bots import HeuristicBot
        self._h = HeuristicBot(claim_threshold=claim_threshold)

    def reset(self, seat, hand, sizes):
        super().reset(seat, hand, sizes)
        self._h.seat = seat

    def act(self, game):
        from .engine import ASK, CLAIM
        probs = self.belief(game)
        conf, s, assign = self._h.best_claim(game, probs)
        asks = game.legal_asks()
        if conf >= self._h.claim_threshold or not asks:
            return (CLAIM, s, assign)
        t, c = max(asks, key=lambda tc: probs[tc[1], tc[0]])
        return (ASK, t, c)
