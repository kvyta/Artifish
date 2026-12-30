"""FishNet: the three-part agent.

  1. Belief encoder ("input part")
       latent H = 6 slots x D  (one per relative seat: me, 2 teammates, 3 opponents)
       for every public event:
           e      = MLP(global event features)
           ctx_j  = attention of slot j over all slots (cross-player reasoning)
           H_j   <- GRUCell([e, slot_features_j, ctx_j], H_j)      (shared weights)
       Belief head: from H, a distribution over "who holds card c" for every card.
       Trained with supervised cross-entropy on the true card locations.

  2. Policy / value heads ("action part") - read H, never write it.
       type   : ask | claim
       ask    : target (3 opponents), then card (54)        [masked]
       claim  : set (9), then owner of each card (self/teammate1/teammate2) [masked]
       The heads receive the belief log-probs as features, so e.g. the card head
       starts from "ask the target for the card they most likely have".
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cards import NUM_CARDS, NUM_SETS
from .encode import G_DIM, S_DIM, OBS_DIM

NEG = -1e9
HAND_OFF = 3 + NUM_CARDS + 2 + NUM_SETS       # where "my hand" sits inside g
SIZE_OFF = HAND_OFF + NUM_CARDS


def masked_logits(logits, mask):
    return logits.masked_fill(mask <= 0, NEG)


class BeliefEncoder(nn.Module):
    RAW = slice(3, 3 + NUM_CARDS + 2 + NUM_SETS)   # card one-hot, success, discard, set one-hot

    def __init__(self, d=64, e=64, c=32):
        super().__init__()
        self.d = d
        self.ev = nn.Sequential(nn.Linear(G_DIM, 128), nn.ReLU(), nn.Linear(128, e), nn.ReLU())
        n_raw = NUM_CARDS + 2 + NUM_SETS
        self.q = nn.Linear(d, c)
        self.k = nn.Linear(d, c)
        self.v = nn.Linear(d, c)
        self.gru = nn.GRUCell(e + S_DIM + c + n_raw, d)
        self.belief = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, NUM_CARDS))
        self.h0 = nn.Parameter(torch.zeros(6, d))

    def initial(self, batch, grad=False):
        h0 = self.h0 if grad else self.h0.detach()
        return h0.unsqueeze(0).expand(batch, 6, self.d).clone()

    def step(self, H, g, s):
        """H [B,6,D], g [B,G_DIM], s [B,6,S_DIM] -> new H."""
        B = H.shape[0]
        e = self.ev(g).unsqueeze(1).expand(B, 6, -1)
        att = torch.softmax(self.q(H) @ self.k(H).transpose(1, 2) / self.q.out_features ** 0.5, -1)
        ctx = att @ self.v(H)
        raw = g[:, self.RAW].unsqueeze(1).expand(B, 6, -1)   # card identity bypasses the bottleneck
        x = torch.cat([e, s, ctx, raw], -1).reshape(B * 6, -1)
        return self.gru(x, H.reshape(B * 6, -1)).reshape(B, 6, -1)

    def run(self, G, S, H=None):
        """G [B,T,G_DIM], S [B,T,6,S_DIM] -> all latents [B,T,6,D]."""
        B, T = G.shape[:2]
        H = self.initial(B, grad=True) if H is None else H
        out = []
        for t in range(T):
            H = self.step(H, G[:, t], S[:, t])
            out.append(H)
        return torch.stack(out, 1)

    @property
    def summary_dim(self):
        return self.d

    def summary(self, H):
        return H

    def belief_logp(self, H, own, rsizes):
        """H [...,6,D], own [...,54], rsizes [...,6] -> log P(holder=j | card c)  [...,54,6].
        Hard facts are applied as a mask: my cards are mine, nobody else holds them,
        and empty-handed players hold nothing."""
        logits = self.belief(H).transpose(-1, -2)                         # [...,54,6]
        own_b = own.unsqueeze(-1) > 0                                      # [...,54,1]
        slot0 = torch.zeros(6, dtype=torch.bool, device=H.device)
        slot0[0] = True
        has = (rsizes > 0).unsqueeze(-2)                                   # [...,1,6]
        cand = torch.where(own_b, slot0.expand_as(logits), (~slot0) & has)
        cand = cand | (~cand.any(-1, keepdim=True))                        # discarded: anything
        return torch.log_softmax(logits.masked_fill(~cand, NEG), -1)


class CardSlotEncoder(nn.Module):
    """v2 latent: every player slot holds a small vector PER CARD  -> H [B, 6, 54, k].

    Same idea as v1 (one latent per player, updated only by events) but the latent
    is factored by card, so "P3 lacks the 10H" has a dedicated place to live.
    For each (player j, card c) cell, a shared GRUCell reads:
        event context e (MLP of the global features), slot role features s_j,
        card facts (is this the asked card / in the asked set / in my hand / discarded),
        pair facts (j asked for c, j was asked for c, j discarded c in a claim),
        a learned card embedding, and two pooled contexts from the previous latent:
        mean over players for card c (exclusion), mean over cards for player j (counting).
    """
    RAW_CARD = slice(3, 3 + NUM_CARDS)

    def __init__(self, k=12, e=32, card_emb=8):
        super().__init__()
        self.k = k
        self.d = k
        self.summary_dim = 2 * k
        self.ev = nn.Sequential(nn.Linear(G_DIM, 64), nn.ReLU(), nn.Linear(64, e), nn.ReLU())
        self.card_emb = nn.Parameter(torch.randn(NUM_CARDS, card_emb) * 0.1)
        inp = e + S_DIM + 4 + 3 + card_emb + 2 * k
        self.gru = nn.GRUCell(inp, k)
        self.belief_out = nn.Linear(k, 1)
        self.h0 = nn.Parameter(torch.zeros(6, NUM_CARDS, k))

    def initial(self, batch, grad=False):
        h0 = self.h0 if grad else self.h0.detach()
        return h0.unsqueeze(0).expand(batch, 6, NUM_CARDS, self.k).clone()

    def step(self, H, g, s):
        B = H.shape[0]
        C = NUM_CARDS
        e = self.ev(g)                                                   # [B,e]
        ev_card = g[:, self.RAW_CARD]                                    # [B,54]
        ev_set = g[:, 3 + C + 2: 3 + C + 2 + NUM_SETS].repeat_interleave(6, -1)
        mine = g[:, HAND_OFF:HAND_OFF + C]
        dead = g[:, SIZE_OFF + 7: SIZE_OFF + 7 + NUM_SETS].repeat_interleave(6, -1)
        card_f = torch.stack([ev_card, ev_set, mine, dead], -1)          # [B,54,4]
        asker, target = s[:, :, 0:1], s[:, :, 1:2]                       # [B,6,1]
        owned = s[:, :, 2:8].repeat(1, 1, NUM_SETS) * ev_set.unsqueeze(1)  # [B,6,54]
        pair_f = torch.stack([asker * ev_card.unsqueeze(1), target * ev_card.unsqueeze(1), owned], -1)
        ctx_card = H.mean(1, keepdim=True).expand(-1, 6, -1, -1)         # [B,6,54,k]
        ctx_slot = H.mean(2, keepdim=True).expand(-1, -1, C, -1)
        x = torch.cat([
            e[:, None, None, :].expand(-1, 6, C, -1),
            s[:, :, None, :].expand(-1, -1, C, -1),
            card_f[:, None].expand(-1, 6, -1, -1),
            pair_f,
            self.card_emb[None, None].expand(B, 6, -1, -1),
            ctx_card, ctx_slot], -1)
        out = self.gru(x.reshape(B * 6 * C, -1), H.reshape(B * 6 * C, -1))
        return out.reshape(B, 6, C, self.k)

    run = BeliefEncoder.run

    def summary(self, H):
        return torch.cat([H.mean(2), H.amax(2)], -1)                     # [B,6,2k]

    def belief_logp(self, H, own, rsizes):
        logits = self.belief_out(H).squeeze(-1).transpose(-1, -2)        # [...,54,6]
        own_b = own.unsqueeze(-1) > 0
        slot0 = torch.zeros(6, dtype=torch.bool, device=H.device)
        slot0[0] = True
        has = (rsizes > 0).unsqueeze(-2)
        cand = torch.where(own_b, slot0.expand_as(logits), (~slot0) & has)
        cand = cand | (~cand.any(-1, keepdim=True))
        return torch.log_softmax(logits.masked_fill(~cand, NEG), -1)


class PolicyHeads(nn.Module):
    def __init__(self, d=64, hid=256):
        super().__init__()
        inp = 6 * d + OBS_DIM + NUM_SETS + 1
        self.trunk = nn.Sequential(nn.Linear(inp, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU())
        self.value = nn.Linear(hid, 1)
        self.type_head = nn.Linear(hid, 2)
        self.target = nn.Sequential(nn.Linear(hid + d + 3, 128), nn.ReLU(), nn.Linear(128, 1))
        self.card = nn.Sequential(nn.Linear(hid + d, 128), nn.ReLU(), nn.Linear(128, NUM_CARDS))
        self.set_head = nn.Linear(hid, NUM_SETS)
        self.alpha = nn.Parameter(torch.tensor(1.0))     # weight on belief for card asks
        self.beta = nn.Parameter(torch.tensor(1.0))      # weight on claim confidence for set
        self.gamma = nn.Parameter(torch.tensor(1.0))     # weight on belief for claim owners

    @staticmethod
    def claim_conf(blp, own):
        """log P(my team can claim set s correctly with the belief-argmax assignment)."""
        mate = torch.logsumexp(blp[..., 1:3], -1).clamp(max=0)      # log P(card on my team)
        best = blp[..., 1:3].max(-1).values                          # best single teammate
        per_card = torch.where(own > 0, torch.zeros_like(best), best)
        conf = per_card.reshape(*per_card.shape[:-1], NUM_SETS, 6).sum(-1)
        return conf.clamp(min=-30), mate

    def forward(self, H, blp, inp):
        """H [B,6,D] latent, blp [B,54,6] belief log-probs (detached), inp: dict of tensors.
        Returns everything needed to sample or score composite actions."""
        conf, _ = self.claim_conf(blp, inp["own"])
        conf = conf * inp["set_mask"]
        best_conf = (conf + (inp["set_mask"] - 1) * 30).max(-1, keepdim=True).values
        obs = inp["obs"]
        # clock features (last 3 obs columns) go last so older checkpoints load by zero-padding
        x = torch.cat([H.flatten(1), obs[:, :-3], conf / 10, best_conf / 10, obs[:, -3:]], -1)
        h = self.trunk(x)
        out = {"h": h, "value": self.value(h).squeeze(-1)}
        out["type"] = masked_logits(self.type_head(h), inp["type_mask"])
        # target: score each opponent using its slot + how likely it holds an askable card
        Hop = H[:, 3:6]                                                  # [B,3,D]
        p_hold = blp[:, :, 3:6].exp()                                    # [B,54,3]
        askable = inp["card_mask"].unsqueeze(-1)
        tfeat = torch.stack([(p_hold * askable).max(1).values,
                             (p_hold * askable).sum(1) / 6,
                             inp["rsizes"][:, 3:6] / 9], -1)             # [B,3,3]
        tin = torch.cat([h.unsqueeze(1).expand(-1, 3, -1), Hop, tfeat], -1)
        out["target"] = masked_logits(self.target(tin).squeeze(-1), inp["target_mask"])
        out["conf"] = conf
        out["set"] = masked_logits(self.set_head(h) + self.beta * conf, inp["set_mask"])
        return out

    def card_logits(self, h, H, blp, target, card_mask):
        """target: [B] in 0..2 (opponent index)."""
        idx = torch.arange(H.shape[0])
        Ht = H[idx, 3 + target]
        lp = blp[idx, :, 3 + target]                                     # [B,54]
        logits = self.card(torch.cat([h, Ht], -1)) + self.alpha * lp.clamp(min=-20)
        return masked_logits(logits, card_mask)

    def owner_logits(self, blp, s, own, rsizes):
        """For the 6 cards of set s: logits over (self, teammate1, teammate2) [B,6,3]."""
        idx = torch.arange(blp.shape[0])
        cards = s.unsqueeze(-1) * 6 + torch.arange(6)                    # [B,6]
        lp = blp[idx.unsqueeze(-1), cards]                               # [B,6,6]
        mine = own[idx.unsqueeze(-1), cards] > 0                         # [B,6]
        logits = torch.cat([torch.zeros_like(lp[..., :1]), self.gamma * lp[..., 1:3].clamp(min=-20)], -1)
        mate_ok = (rsizes[:, 1:3] > 0).unsqueeze(1).expand(-1, 6, -1)
        mate_ok = mate_ok | (~mate_ok.any(-1, keepdim=True))
        mask = torch.where(mine.unsqueeze(-1),
                           torch.tensor([True, False, False]).expand(*mine.shape, 3),
                           torch.cat([torch.zeros_like(mate_ok[..., :1]), mate_ok], -1))
        return logits.masked_fill(~mask, NEG), mine


class FishNet(nn.Module):
    def __init__(self, d=64, arch="card"):
        super().__init__()
        self.arch = arch
        self.enc = CardSlotEncoder(k=d) if arch == "card" else BeliefEncoder(d=d)
        self.pi = PolicyHeads(d=self.enc.summary_dim)

    # ---- action sampling / scoring --------------------------------------------------
    def evaluate(self, H, inp, actions=None, greedy=False):
        """If actions is None: sample (or argmax) composite actions.
        Returns dict(actions, logp, entropy, value).
        actions: LongTensor [B,10] = type, target, card, set, owner[6]"""
        with torch.no_grad():
            blp = self.enc.belief_logp(H, inp["own"], inp["rsizes"])
        Hfull = H
        H = self.enc.summary(Hfull)
        o = self.pi(H, blp, inp)
        B = H.shape[0]
        sample = actions is None

        def pick(logits):
            if greedy:
                return logits.argmax(-1)
            return torch.distributions.Categorical(logits=logits).sample()

        def lp_ent(logits, a):
            logp = torch.log_softmax(logits, -1)
            p = logp.exp()
            ent = -(p * logp.clamp(min=-30)).sum(-1)
            return logp.gather(-1, a.unsqueeze(-1)).squeeze(-1), ent

        if sample:
            actions = torch.zeros(B, 10, dtype=torch.long)
            actions[:, 0] = pick(o["type"])
            actions[:, 1] = pick(o["target"])
        lp_t, ent_t = lp_ent(o["type"], actions[:, 0])
        lp_tg, ent_tg = lp_ent(o["target"], actions[:, 1])
        cl = self.pi.card_logits(o["h"], H, blp, actions[:, 1], inp["card_mask"])
        if sample:
            actions[:, 2] = pick(cl)
            actions[:, 3] = pick(o["set"])
        lp_c, ent_c = lp_ent(cl, actions[:, 2])
        lp_s, ent_s = lp_ent(o["set"], actions[:, 3])
        ol, mine = self.pi.owner_logits(blp, actions[:, 3], inp["own"], inp["rsizes"])
        if sample:
            actions[:, 4:10] = pick(ol)
        lp_o, ent_o = lp_ent(ol, actions[:, 4:10])
        lp_o = lp_o.masked_fill(mine, 0).sum(-1)
        ent_o = ent_o.masked_fill(mine, 0).sum(-1)
        is_ask = (actions[:, 0] == 0).float()
        logp = lp_t + is_ask * (lp_tg + lp_c) + (1 - is_ask) * (lp_s + lp_o)
        ent = ent_t + is_ask * (ent_tg + ent_c) + (1 - is_ask) * (ent_s + ent_o)
        return {"actions": actions, "logp": logp, "entropy": ent, "value": o["value"]}


def load_net(path):
    ck = torch.load(path, weights_only=False)
    if "state" not in ck:                      # bare state_dict (v1, d=64)
        ck = {"d": 64, "state": ck}
    net = FishNet(d=ck["d"], arch=ck.get("arch", "slot"))
    own = net.state_dict()
    for k, v in ck["state"].items():         # tolerate added input features: zero-pad
        if k in own and own[k].shape != v.shape and v.dim() == 2 and own[k].shape[0] == v.shape[0]:
            pad = torch.zeros_like(own[k])
            pad[:, :v.shape[1]] = v
            ck["state"][k] = pad
    net.load_state_dict(ck["state"], strict=False)
    return net


def save_net(net, path):
    torch.save({"d": net.enc.d, "arch": net.arch, "state": net.state_dict()}, path)
