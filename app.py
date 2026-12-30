"""Browser front-end for Fish.

    python app.py            # opens http://localhost:8765 in your browser
    python app.py --port 9000 --no-browser

Standard library only (plus the torch/numpy the agent already needs).
The page is web/index.html; this file serves it and a small JSON API:
    GET  /api/meta    card names, set names, available checkpoints and agent kinds
    POST /api/new     start a game with the options chosen on the menu page
    GET  /api/state   everything the page needs to draw the table
    POST /api/step    let the AI whose turn it is make one move
    POST /api/act     the human's move: {"type":"ask","target":3,"card":17}
                      or {"type":"claim","set":2,"assign":{"12":0,"13":2,...}}
"""
import argparse, glob, json, os, random, threading, webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

import numpy as np
import torch

from fish.cards import CARD_NAMES, SET_NAMES, set_cards, team_of
from fish.engine import Game, ASK, CLAIM
from fish.bots import HeuristicBot, RandomBot
from fish.agent import NeuralAgent, BeliefGreedyAgent
from fish.model import load_net

ROOT = os.path.dirname(os.path.abspath(__file__))
KINDS = {
    "ai": "AI (PPO)",
    "belief-greedy": "AI (belief rules)",
    "heuristic": "Heuristic bot",
    "random": "Random bot",
}
_nets = {}


def get_net(path):
    if path not in _nets:
        _nets[path] = load_net(path)
    return _nets[path]


def make_agent(kind, net, rng):
    if kind == "ai":
        return NeuralAgent(net, greedy=True)
    if kind == "belief-greedy":
        return BeliefGreedyAgent(net)
    if kind == "heuristic":
        return HeuristicBot(rng.randrange(1 << 30))
    return RandomBot(rng.randrange(1 << 30))


class Session:
    def __init__(self, opts):
        self.opts = opts
        self.watch = opts.get("mode") == "watch"
        seed = opts.get("seed")
        seed = int(seed) if str(seed or "").strip().lstrip("-").isdigit() else random.randrange(1 << 30)
        self.seed = seed
        rng = random.Random(seed)
        net = get_net(opts.get("model") or default_model())
        mates, opps = opts.get("teammates", "ai"), opts.get("opponents", "ai")
        start = 0 if opts.get("start") == "you" else None
        self.game = Game(seed=seed, max_events=int(opts.get("max_events") or 100), start_player=start)
        self.kinds = []
        self.agents = []
        for s in range(6):
            if s == 0 and not self.watch:
                self.kinds.append("you")
                self.agents.append(None)
            else:
                k = (opts.get("you_as", "ai") if s == 0 else mates if s % 2 == 0 else opps)
                self.kinds.append(k)
                self.agents.append(make_agent(k, net, rng))
        # a silent network observer sitting in seat 0, used for the "hints" overlay
        self.hinter = NeuralAgent(net)
        g = self.game
        sizes = g.hand_sizes()
        for s, a in enumerate(self.agents):
            if a is not None:
                a.reset(s, g.hand(s), sizes)
        self.hinter.reset(0, g.hand(0), sizes)

    def _apply(self, action):
        g = self.game
        ev = g.step(action)
        sizes = g.hand_sizes()
        for s, a in enumerate(self.agents):
            if a is not None:
                a.observe(ev, sizes, g.hand(s))
        self.hinter.observe(ev, sizes, g.hand(0))

    def human_turn(self):
        return not self.game.done and self.agents[self.game.current] is None

    def step(self):
        if self.game.done or self.human_turn():
            return
        self._apply(self.agents[self.game.current].act(self.game))

    def act(self, a):
        g = self.game
        if not self.human_turn():
            raise ValueError("not your turn")
        if a["type"] == "ask":
            t, c = int(a["target"]), int(a["card"])
            if (t, c) not in g.legal_asks(0):
                raise ValueError("illegal ask")
            self._apply((ASK, t, c))
        else:
            s = int(a["set"])
            if s not in g.claimable_sets(0):
                raise ValueError("you must hold a card of that set")
            assign = {int(k): int(v) for k, v in a["assign"].items()}
            if set(assign) != set(set_cards(s)) or any(team_of(p) != 0 for p in assign.values()):
                raise ValueError("assign every card of the set to someone on your team")
            mine = set(g.hand(0))
            for c in set_cards(s):
                if (c in mine) != (assign[c] == 0):
                    raise ValueError("your own cards are yours; other cards go to teammates")
            self._apply((CLAIM, s, assign))

    def state(self):
        g = self.game
        sizes = g.hand_sizes()
        reveal = self.watch or g.done or bool(self.opts.get("reveal"))
        evs = []
        for ev in g.events:
            e = {k: v for k, v in ev.items() if k not in ("owners", "assignment")}
            if ev["type"] == CLAIM:
                e["owners"] = {str(c): o for c, o in ev["owners"].items()}
                e["assignment"] = {str(c): o for c, o in ev["assignment"].items()}
            e["type"] = "ask" if ev["type"] == ASK else "claim"
            evs.append(e)
        st = {
            "seed": self.seed, "watch": self.watch, "done": g.done,
            "current": g.current, "scores": g.scores, "claimed": g.claimed,
            "sizes": sizes, "events": evs,
            "events_left": max(0, g.max_events - len(g.events)), "max_events": g.max_events,
            "seats": [{"seat": s, "kind": self.kinds[s],
                       "name": "You" if self.kinds[s] == "you" else KINDS[self.kinds[s]],
                       "team": team_of(s)} for s in range(6)],
            "hands": [g.hand(s) if (s == 0 and not self.watch) or reveal else None for s in range(6)],
            "your_turn": self.human_turn(),
            "forced": (not g.done) and g.forced_claim(),
        }
        if self.human_turn():
            asks = g.legal_asks(0)
            st["ask_targets"] = sorted({t for t, _ in asks})
            st["ask_cards"] = sorted({c for _, c in asks})
            st["claimable"] = g.claimable_sets(0)
        if self.opts.get("hints") and not self.watch and not g.done:
            p = self.hinter.belief(g)
            st["hints"] = np.round(p, 3).tolist()
        return st


def default_model():
    p = os.path.join(ROOT, "checkpoints", "final.pt")
    return p if os.path.exists(p) else (list_models() or [None])[0]


def list_models():
    return sorted(glob.glob(os.path.join(ROOT, "checkpoints", "*.pt")))


SESSION = {"s": None}
LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(ROOT, "web", "index.html"), "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if self.path == "/api/meta":
            dm = default_model()
            return self._send(200, {
                "cards": CARD_NAMES, "sets": SET_NAMES, "kinds": KINDS,
                "models": [{"path": p, "name": os.path.basename(p)} for p in list_models()],
                "default_model": dm})
        if self.path == "/api/state":
            with LOCK:
                s = SESSION["s"]
                return self._send(200, s.state() if s else {"none": True})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            body = self._body()
            with LOCK:
                if self.path == "/api/new":
                    SESSION["s"] = Session(body)
                elif self.path == "/api/step":
                    SESSION["s"].step()
                elif self.path == "/api/act":
                    SESSION["s"].act(body)
                else:
                    return self._send(404, {"error": "not found"})
                return self._send(200, SESSION["s"].state())
        except (ValueError, KeyError, TypeError) as e:
            return self._send(400, {"error": str(e)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://localhost:{args.port}"
    print(f"Fish is running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
