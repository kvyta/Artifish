"""Head-to-head evaluation: team A (seats of one parity) vs team B, alternating sides."""
import sys, random, argparse, numpy as np, torch
from fish.model import load_net
from fish.agent import NeuralAgent, BeliefGreedyAgent
from fish.bots import HeuristicBot, RandomBot, play_game

def make(kind, net, rng):
    if kind == "ai": return NeuralAgent(net, greedy=True)
    if kind == "ai-sample": return NeuralAgent(net, greedy=False)
    if kind == "belief-greedy": return BeliefGreedyAgent(net)
    if kind == "heuristic": return HeuristicBot(rng.randrange(1 << 30))
    if kind == "random": return RandomBot(rng.randrange(1 << 30))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--model", default="checkpoints/final.pt")
    ap.add_argument("--games", type=int, default=200)
    args = ap.parse_args()
    torch.set_num_threads(1)
    net = load_net(args.model); rng = random.Random(1)
    wins, diffs = [], []
    for i in range(args.games):
        ta = i % 2
        agents = [make(args.a if s % 2 == ta else args.b, net, rng) for s in range(6)]
        g = play_game(agents, seed=50000 + i)
        wins.append(g.scores[ta] > g.scores[1 - ta]); diffs.append(g.scores[ta] - g.scores[1 - ta])
    w = np.mean(wins); se = np.sqrt(w * (1 - w) / len(wins))
    print(f"{args.a} vs {args.b}: win {w:.3f} ± {se:.3f}  set diff {np.mean(diffs):+.2f}  ({args.games} games)")
