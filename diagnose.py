"""Compare the learned agent's play statistics with the heuristic bot's."""
import sys, random, numpy as np, torch
from fish.model import load_net
from fish.rollout import run_games
from fish.bots import HeuristicBot
from fish.cards import team_of
torch.set_num_threads(1)
net = load_net(sys.argv[1]); greedy = len(sys.argv) > 2 and sys.argv[2] == "greedy"
rng = random.Random(7); pls, teams = [], []
for i in range(96):
    t = i % 2; teams.append(t)
    pls.append(["L" if s % 2 == t else HeuristicBot(rng.randrange(1 << 30)) for s in range(6)])
games, _ = run_games({"L": net}, pls, record=False, seed=7, greedy=greedy)
st = {k: {"ask": 0, "ok": 0, "claim": 0, "cok": 0, "forced": 0, "pts": 0} for k in ("AI", "heur")}
for g, t in zip(games, teams):
    for i, ev in enumerate(g.events):
        who = ev["asker"] if ev["type"] == 0 else ev["claimer"]
        k = "AI" if team_of(who) == t else "heur"
        if ev["type"] == 0:
            st[k]["ask"] += 1; st[k]["ok"] += ev["success"]
        else:
            st[k]["claim"] += 1; st[k]["cok"] += ev["success"]; st[k]["forced"] += i >= g.max_events
    st["AI"]["pts"] += g.scores[t]; st["heur"]["pts"] += g.scores[1 - t]
for k, v in st.items():
    print(f"{k:5s} asks/game {v['ask']/96:5.1f}  ask-success {v['ok']/max(v['ask'],1):.2f}  "
          f"claims/game {v['claim']/96:.1f}  claim-acc {v['cok']/max(v['claim'],1):.2f}  "
          f"forced {v['forced']/max(v['claim'],1):.2f}  pts/game {v['pts']/96:.2f}")
print("win", np.mean([g.scores[t] > g.scores[1-t] for g, t in zip(games, teams)]))
