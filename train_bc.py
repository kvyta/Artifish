"""Phase 2a: behaviour cloning of the belief-greedy teacher into the policy heads.

The teacher uses the network's OWN belief, so this only teaches the heads how to read
the latent; PPO (phase 2b) then improves on the teacher."""
import argparse, random, time
import numpy as np, torch
from fish.model import load_net, save_net
from fish.bots import HeuristicBot
from fish.rollout import run_games, INP_KEYS
from train_ppo import evaluate

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="checkpoints/belief.pt")
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--out", default="checkpoints/bc.pt")
    args = ap.parse_args()
    torch.set_num_threads(2)
    net = load_net(args.init)
    opt = torch.optim.Adam(net.pi.parameters(), lr=1e-3)
    rng = random.Random(0)
    buf = []
    for r in range(args.rounds):
        t0 = time.time()
        pls = []
        for _ in range(args.games):
            lt = rng.randrange(2)
            opp = rng.random() < 0.5
            pls.append(["T" if (s % 2 == lt or not opp) else HeuristicBot(rng.randrange(1 << 30))
                        for s in range(6)])
        _, trajs = run_games({"T": net}, pls, learner_key="T", teacher_key="T", seed=rng.randrange(1 << 30))
        for tr in trajs:
            buf += list(zip(tr.H, tr.inp, tr.act))
        buf = buf[-60000:]
        H = torch.as_tensor(np.stack([b[0] for b in buf]))
        inp = {k: torch.as_tensor(np.stack([b[1][k] for b in buf])) for k in INP_KEYS}
        A = torch.as_tensor(np.stack([b[2] for b in buf]))
        N = len(buf)
        losses = []
        for ep in range(2):
            perm = torch.randperm(N)
            for i in range(0, N, 512):
                b = perm[i:i + 512]
                out = net.evaluate(H[b], {k: v[b] for k, v in inp.items()}, actions=A[b])
                loss = -out["logp"].clamp(min=-20).mean()
                opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
        w, d = evaluate(net, seed=777, greedy=True)
        print(f"round {r} buf {N} nll {np.mean(losses[-20:]):.3f}  eval vs heuristic win {w:.2f} diff {d:+.2f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        save_net(net, args.out)
