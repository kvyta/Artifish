"""Phase 1: supervised training of the belief encoder on bot games."""
import argparse, os, pickle, random, time
import numpy as np
import torch
from multiprocessing import Pool

from fish.data import gen_game, batch_seqs, belief_loss
from fish.bots import HeuristicBot
from fish.model import FishNet


def _gen(seed):
    return gen_game(seed)


def _gen_test(seed):
    stats = {}
    lineup = [HeuristicBot(seed * 6 + k) for k in range(6)]
    return gen_game(seed, lineup=lineup, tracker_stats=stats), stats


def evaluate(net, test):
    net.eval()
    tot, acc, n = 0.0, 0.0, 0
    with torch.no_grad():
        for i in range(0, len(test), 96):
            G, S, Y, M = batch_seqs(test[i:i + 96])
            l, a, k = belief_loss(net.enc, G, S, Y, M)
            tot += float(l) * int(k); acc += float(a) * int(k); n += int(k)
    net.train()
    return tot / n, acc / n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=3000)
    ap.add_argument("--test", type=int, default=150)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", default="checkpoints/belief.pt")
    ap.add_argument("--d", type=int, default=12)
    ap.add_argument("--arch", default="card", choices=["card", "slot"])
    ap.add_argument("--lr", type=float, default=2e-3)
    args = ap.parse_args()
    torch.set_num_threads(2)
    os.makedirs("checkpoints", exist_ok=True)
    t0 = time.time()
    cache = f"checkpoints/data_{args.games}_{args.test}.pkl"
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            train, res = pickle.load(f)
    else:
        with Pool(2) as pool:
            train = [s for g in pool.imap_unordered(_gen, range(args.games), chunksize=20) for s in g]
            res = pool.map(_gen_test, range(10**6, 10**6 + args.test))
        with open(cache, "wb") as f:
            pickle.dump((train, res), f)
    test = [s for g, _ in res for s in g]
    st = {k: sum(r[1][k] for r in res) for k in ("nll", "acc", "n")}
    print(f"data: {len(train)} train seqs, {len(test)} test seqs in {time.time()-t0:.0f}s")
    print(f"TRACKER baseline on test: nll {st['nll']/st['n']:.3f}  acc {st['acc']/st['n']:.3f}", flush=True)

    net = FishNet(d=args.d, arch=args.arch)
    opt = torch.optim.Adam(net.enc.parameters(), lr=args.lr)
    steps = args.epochs * len(train) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    nll, acc = evaluate(net, test)
    print(f"init: nll {nll:.3f} acc {acc:.3f}", flush=True)
    step = 0
    for ep in range(args.epochs):
        random.shuffle(train)
        t1 = time.time()
        for i in range(0, len(train) - args.batch + 1, args.batch):
            G, S, Y, M = batch_seqs(train[i:i + args.batch])
            loss, a, _ = belief_loss(net.enc, G, S, Y, M)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.enc.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 100 == 0:
                print(f"  step {step}/{steps} loss {loss.item():.3f} acc {float(a):.3f}", flush=True)
        nll, acc = evaluate(net, test)
        print(f"epoch {ep}: test nll {nll:.3f} acc {acc:.3f}  ({time.time()-t1:.0f}s)", flush=True)
        torch.save({"d": args.d, "arch": args.arch, "state": net.state_dict()}, args.out)
