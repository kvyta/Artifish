"""Phase 2: PPO self-play for the action heads (+ continued belief training).

Each iteration:
  1. play a batch of games: learner team vs {itself, a past checkpoint, heuristic bots}
  2. PPO on the learner's decisions (policy/value heads read the stored latent)
  3. a few supervised belief steps on the same games (the encoder follows the
     learner's changing play style)
"""
import argparse, copy, os, random, time
import numpy as np
import torch

from fish.model import FishNet, load_net, save_net
from fish.bots import HeuristicBot
from fish.rollout import run_games, INP_KEYS
from fish.data import batch_seqs, belief_loss


def lineup(kind, rng, learner_team):
    pl = []
    for seat in range(6):
        if seat % 2 == learner_team or kind == "self":
            pl.append("L")
        elif kind == "pool":
            pl.append("P")
        else:
            pl.append(HeuristicBot(rng.randrange(1 << 30)))
    return pl


def gae(rew, val, gamma, lam):
    adv = np.zeros(len(rew), np.float32)
    last = 0.0
    for i in reversed(range(len(rew))):
        nxt = val[i + 1] if i + 1 < len(val) else 0.0
        d = rew[i] + gamma * nxt - val[i]
        last = d + gamma * lam * last
        adv[i] = last
    return adv, adv + np.asarray(val, np.float32)


def evaluate(net, n=96, seed=0, greedy=False):
    rng = random.Random(seed)
    pls, teams = [], []
    for i in range(n):
        t = i % 2
        teams.append(t)
        pls.append(lineup("heur", rng, t))
    net.eval()
    games, _ = run_games({"L": net}, pls, learner_key=None, record=False, seed=seed, greedy=greedy)
    net.train()
    wins = np.mean([g.scores[t] > g.scores[1 - t] for g, t in zip(games, teams)])
    diff = np.mean([g.scores[t] - g.scores[1 - t] for g, t in zip(games, teams)])
    return wins, diff


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="checkpoints/belief.pt")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--games", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent", type=float, default=0.005)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--win_bonus", type=float, default=1.0)
    ap.add_argument("--rscale", type=float, default=0.25)
    ap.add_argument("--mix", default="0.4,0.3,0.3", help="P(self), P(pool), P(heuristic)")
    ap.add_argument("--belief_steps", type=int, default=2)
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--out", default="checkpoints/ppo.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--value_warmup", type=int, default=0, help="iterations training only the value head")
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    net = load_net(args.init)
    pool = [copy.deepcopy(net.state_dict())]
    pool_net = FishNet(d=net.enc.d, arch=net.arch)
    opt_pi = torch.optim.Adam(net.pi.parameters(), lr=args.lr)
    opt_enc = torch.optim.Adam(net.enc.parameters(), lr=3e-4)
    mix = [float(x) for x in args.mix.split(",")]
    best = -1

    w, d = evaluate(net, greedy=True)
    print(f"iter 0 eval vs heuristic: win {w:.2f} diff {d:+.2f}", flush=True)
    for it in range(1, args.iters + 1):
        t0 = time.time()
        pool_net.load_state_dict(rng.choice(pool))
        pls = []
        for _ in range(args.games):
            kind = rng.choices(["self", "pool", "heur"], weights=mix)[0]
            pls.append(lineup(kind, rng, rng.randrange(2)))
        games, trajs = run_games({"L": net, "P": pool_net}, pls, learner_key="L",
                                 seed=rng.randrange(1 << 30))
        # ---- build PPO batch
        # win bonus is added to each learner seat's final decision
        H, inps, acts, logp, adv, ret = [], [], [], [], [], []
        for tr in trajs:
            if not tr.act:
                continue
            rew = list(tr.rew)
            rew[-1] += tr.bonus * args.win_bonus
            rew = [x * args.rscale for x in rew]
            a, r = gae(rew, tr.value, args.gamma, args.lam)
            H += tr.H; inps += tr.inp; acts += tr.act; logp += tr.logp
            adv.append(a); ret.append(r)
        H = torch.as_tensor(np.stack(H))
        inp = {k: torch.as_tensor(np.stack([d[k] for d in inps])) for k in INP_KEYS}
        acts = torch.as_tensor(np.stack(acts))
        logp = torch.as_tensor(np.array(logp, np.float32))
        adv = torch.as_tensor(np.concatenate(adv))
        ret = torch.as_tensor(np.concatenate(ret))
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
        N = len(adv)
        stats = []
        for ep in range(4):
            perm = torch.randperm(N)
            for i in range(0, N, 512):
                b = perm[i:i + 512]
                out = net.evaluate(H[b], {k: v[b] for k, v in inp.items()}, actions=acts[b])
                ratio = (out["logp"] - logp[b]).exp()
                pg = -torch.min(ratio * adv_n[b], ratio.clamp(0.8, 1.2) * adv_n[b]).mean()
                vl = (out["value"] - ret[b]).pow(2).mean()
                ent = out["entropy"].mean()
                loss = pg + 0.5 * vl - args.ent * ent
                if it <= args.value_warmup:          # fit the critic before moving the policy
                    loss = 0.5 * vl
                opt_pi.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.pi.parameters(), 0.5)
                opt_pi.step()
                with torch.no_grad():
                    kl = (logp[b] - out["logp"]).mean()
                stats.append((pg.item(), vl.item(), ent.item(), kl.item()))
        # ---- keep the belief encoder trained on the current play distribution
        seqs = [{"G": np.stack(t.G), "S": np.stack(t.S), "Y": np.stack(t.Y)} for t in trajs]
        rng.shuffle(seqs)
        bl = []
        for k in range(args.belief_steps):
            chunk = seqs[k * 48:(k + 1) * 48]
            if not chunk:
                break
            G, S, Y, M = batch_seqs(chunk)
            l, a, _ = belief_loss(net.enc, G, S, Y, M)
            opt_enc.zero_grad(); l.backward()
            torch.nn.utils.clip_grad_norm_(net.enc.parameters(), 1.0)
            opt_enc.step(); bl.append((l.item(), a.item()))
        s = np.mean(stats, 0)
        claims = float((acts[:, 0] == 1).float().mean())
        print(f"iter {it} dec {N} pg {s[0]:+.3f} v {s[1]:.3f} ent {s[2]:.2f} kl {s[3]:.4f} "
              f"claim% {claims:.2f} belief {np.mean([x[0] for x in bl]):.3f}/{np.mean([x[1] for x in bl]):.3f} "
              f"len {np.mean([len(g.events) for g in games]):.0f} ({time.time()-t0:.0f}s)", flush=True)
        if it % args.eval_every == 0:
            w, d = evaluate(net, seed=12345, greedy=True)
            print(f"iter {it} eval vs heuristic: win {w:.2f} diff {d:+.2f}", flush=True)
            pool.append(copy.deepcopy(net.state_dict()))
            pool = pool[-10:]
            save_net(net, args.out.replace(".pt", "_last.pt"))
            if w > best:
                best = w
                save_net(net, args.out)
