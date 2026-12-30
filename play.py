"""Play Fish in the terminal against the trained agent.

    python play.py                          # you = P0, AI teammates P2,P4 vs AI P1,P3,P5
    python play.py --opponents heuristic    # face the hand-coded bot instead
    python play.py --opponents belief-greedy  # hand rules driven by the network's belief
    python play.py --watch                  # just watch 6 AIs play
Commands on your turn:
    ask P3 10H        ask P3 for the 10 of hearts   (cards: 2S..7S, 9H..AH, 8D, JkR, JkB)
    claim             claim a set (you'll be prompted)
    log               show the full history
    hand              show your hand
"""
import argparse, random

from fish.cards import CARD_NAMES, SET_NAMES, parse_card, set_cards, card_set, team_of
from fish.engine import Game, ASK, CLAIM
from fish.bots import HeuristicBot
from fish.agent import NeuralAgent, BeliefGreedyAgent
from fish.model import load_net


def fmt_hand(cards):
    by = {}
    for c in cards:
        by.setdefault(card_set(c), []).append(CARD_NAMES[c])
    return "  ".join(f"[{SET_NAMES[s]}: {' '.join(v)}]" for s, v in sorted(by.items()))


def fmt_event(ev):
    if ev["type"] == ASK:
        return (f"P{ev['asker']} asks P{ev['target']} for {CARD_NAMES[ev['card']]} -> "
                f"{'YES' if ev['success'] else 'no'}")
    who = ", ".join(f"{CARD_NAMES[c]}@P{o}" for c, o in ev["owners"].items())
    return (f"P{ev['claimer']} claims {SET_NAMES[ev['set']]} -> "
            f"{'CORRECT' if ev['success'] else 'WRONG'}   (actual: {who})")


class Human:
    def reset(self, seat, hand, sizes):
        self.seat = seat

    def observe(self, ev, sizes, hand):
        pass

    def act(self, g):
        me = self.seat
        while True:
            print(f"\nScore  you(team {team_of(me)}): {g.scores[team_of(me)]}   them: {g.scores[1-team_of(me)]}"
                  f"   | cards: " + " ".join(f"P{s}={n}" for s, n in enumerate(g.hand_sizes())))
            print("Your hand:", fmt_hand(g.hand(me)))
            if g.forced_claim():
                print("(You must claim now.)")
            try:
                cmd = input("> ").strip().split()
            except EOFError:
                raise SystemExit("\nbye")
            if not cmd:
                continue
            try:
                if cmd[0] == "log":
                    for i, ev in enumerate(g.events):
                        print(f"{i:3d}. {fmt_event(ev)}")
                elif cmd[0] == "hand":
                    continue
                elif cmd[0] == "ask":
                    t, c = int(cmd[1].upper().lstrip("P")), parse_card(cmd[2])
                    if (t, c) not in g.legal_asks(me):
                        print("Illegal ask (opponent with cards; a card you lack from a set you hold).")
                        continue
                    return (ASK, t, c)
                elif cmd[0] == "claim":
                    sets = g.claimable_sets(me)
                    for s in sets:
                        print(f"  {s}: {SET_NAMES[s]}")
                    s = int(input("set number> "))
                    if s not in sets:
                        print("You must hold a card of that set.")
                        continue
                    mates = [p for p in range(6) if team_of(p) == team_of(me) and p != me]
                    hand = set(g.hand(me))
                    assign = {}
                    for c in set_cards(s):
                        if c in hand:
                            assign[c] = me
                        else:
                            p = int(input(f"  who has {CARD_NAMES[c]}? P{mates[0]} or P{mates[1]}> ").upper().lstrip("P"))
                            if p not in mates:
                                raise ValueError
                            assign[c] = p
                    return (CLAIM, s, assign)
                else:
                    print(__doc__)
            except (ValueError, IndexError, KeyError):
                print("Couldn't parse that.  Examples:  ask P3 10H   |   claim   |   log")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/final.pt")
    ap.add_argument("--opponents", choices=["ai", "heuristic", "belief-greedy"], default="ai")
    ap.add_argument("--teammates", choices=["ai", "heuristic", "belief-greedy"], default="ai")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    net = load_net(args.model)
    rng = random.Random(args.seed)
    make = {"ai": lambda: NeuralAgent(net), "heuristic": lambda: HeuristicBot(rng.randrange(1 << 30)),
            "belief-greedy": lambda: BeliefGreedyAgent(net)}
    agents = []
    for seat in range(6):
        if seat == 0 and not args.watch:
            agents.append(Human())
        elif seat % 2 == 0:
            agents.append(make[args.teammates]())
        else:
            agents.append(make[args.opponents]())
    g = Game(seed=args.seed)
    sizes = g.hand_sizes()
    for s, a in enumerate(agents):
        a.reset(s, g.hand(s), sizes)
    print("You are P0; teammates P2, P4; opponents P1, P3, P5." if not args.watch else "Watching.")
    print(f"P{g.current} starts.")
    while not g.done:
        ev = g.step(agents[g.current].act(g))
        sizes = g.hand_sizes()
        for s, a in enumerate(agents):
            a.observe(ev, sizes, g.hand(s))
        print(fmt_event(ev))
    print(f"\nFinal score: team 0 (P0,P2,P4) {g.scores[0]} - team 1 (P1,P3,P5) {g.scores[1]}")
