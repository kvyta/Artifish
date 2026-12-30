# Fish AI — a small belief-latent agent trained on CPU

A proof-of-concept agent for the 6-player card game Fish (a.k.a. Literature),
built around the idea of a **latent memory per player that only events can update**,
with separate **action heads that read it**.

Everything here was trained on a 2-core CPU in roughly two hours total.

## Play

**In the browser, nothing to install.** The game, the bots and the trained network all run in
JavaScript (`web/fish.js`), with the weights in `web/model.js`. Either:

* open `index.html` directly (double-click it), or
* put the repo on GitHub and turn on Pages: **Settings → Pages → Build and deployment →
  Source: Deploy from a branch → Branch: `main`, folder `/ (root)` → Save**. After a minute
  the game is live at `https://<your-username>.github.io/<repo-name>/`.

The menu page lets you pick play or watch mode, who your teammates and opponents are
(AI (PPO), AI (belief rules), heuristic bot, random bot), who starts, AI speed, and
hints (the network's guesses for where each card is, shown as percentages).
Under Advanced you can set the move cap and a seed.

At the table: click an opponent's seat, then a card, to ask. Use the "Claim a set" tab
to pick a set and assign each card you don't hold to P2 or P4.

The JavaScript port was checked against the Python code: replaying the same games gives
identical network decisions (401 of 401) and belief probabilities within 5e-6.

**Python** (needs `pip install torch numpy` and `checkpoints/final.pt`):
```bash
python app.py                    # serves the same page at http://localhost:8765
python play.py                   # the original terminal version
python compare.py ai heuristic --games 200   # head-to-head evaluation
python export_web.py             # re-export a checkpoint to web/model.js after retraining
```

## Results (300 fresh games each, ± = 1 standard error)

| Agent (team of 3)                                   | vs heuristic bot          |
|-----------------------------------------------------|---------------------------|
| v1 latent (6 × 64 GRU slots) + PPO from scratch     | 48.7% ± 2.9               |
| v2 latent (6 × 54 × 12 per-card cells) + PPO scratch| 54.0% ± 2.9               |
| v2 + behaviour cloning                              | 62.3% ± 2.8               |
| **v2 + BC + PPO fine-tune (`final.pt`)**            | **66.3% ± 2.7**, +2.3 sets/game |
| hand rules on the network's belief (ablation)       | 73.0% ± 2.6               |
| `final.pt` vs random bots                           | 99% (100 games)           |
| `final.pt` vs hand rules on its own belief          | 49.3% ± 2.9 (a tie)       |

Belief quality (held-out heuristic games, cards not in my hand, lower NLL is better):

| Model                         | NLL   | top-1 accuracy | P on cards the tracker knows for certain |
|-------------------------------|-------|----------------|------------------------------------------|
| uniform guess                 | 1.609 | 0.20           | —                                        |
| hand-coded tracker (Sinkhorn) | 1.204 | 0.456          | 1.00                                     |
| v1 slot GRU, d=64 / d=128     | 1.29  | 0.42           | 0.60                                     |
| **v2 per-card latent**        | **1.121** | **0.476**  | **0.99**                                 |

## Rules as implemented (`fish/engine.py`)

* Seats alternate teams: P0,P2,P4 vs P1,P3,P5. A random player starts.
* Failed ask → the asked player moves next. Empty-handed players can't be asked.
* After a claim the claimer keeps the turn. If they are out of cards, the turn goes to a teammate with cards,
  and if there is none, to an opponent with cards.
* A claim needs ≥1 card of the set in the claimer's hand. Right or wrong, the set is discarded and
  everyone sees who held which card.
* After **100 events**, or when no opponent has cards, the player to move **must claim**.

## Files

```
fish/cards.py     card/set ids, seat helpers (relative seat order: me, mate, mate, opp, opp, opp)
fish/engine.py    the game
fish/tracker.py   exact logical card tracker + Sinkhorn probability estimate
fish/bots.py      RandomBot, HeuristicBot (tracker + greedy rules), play_game()
fish/encode.py    event -> tensors from one player's point of view; legal-action masks
fish/model.py     FishNet = encoder (input part) + PolicyHeads (action part)
fish/rollout.py   batched lock-step games, trajectory recording, belief-greedy teacher
fish/data.py      bot-game data for supervised belief training; belief loss
fish/agent.py     NeuralAgent / BeliefGreedyAgent wrappers for play
train_belief.py   phase 1: supervised belief training
train_bc.py       phase 2a: imitation of the belief-greedy teacher
train_ppo.py      phase 2b: PPO self-play (+ continued belief training)
index.html        browser game (menu + table); what GitHub Pages serves
web/fish.js       JavaScript port: engine, tracker, bots, network inference, game session
web/model.js      trained weights (from export_web.py)
app.py            optional local server for index.html
export_web.py     checkpoint -> web/model.js
play.py compare.py diagnose.py
checkpoints/      PyTorch checkpoints (not needed by the website)
logs/             every training run, numbered in the order it happened
```

## Reproduce

```bash
python train_belief.py --arch card --d 12 --epochs 4 --lr 3e-3   # ~6 min data + ~25 min
python train_bc.py                                                # ~4 min
python train_ppo.py --init checkpoints/bc.pt --iters 150 --lr 1e-4 --ent 0.001 \
                    --value_warmup 10 --out checkpoints/ppo_ft.pt # ~20 min, keeps best by eval
```
