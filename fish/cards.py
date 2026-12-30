"""Card and set definitions for Fish (a.k.a. Literature / Canadian Fish).

54 cards, 9 sets of 6. Card index c = set_id * 6 + position_in_set.
  sets 0-3 : low (2-7)  of Spades, Hearts, Diamonds, Clubs
  sets 4-7 : high (9-A) of Spades, Hearts, Diamonds, Clubs
  set  8   : the four 8s + two jokers
"""

NUM_CARDS = 54
NUM_SETS = 9
SET_SIZE = 6
NUM_PLAYERS = 6

SUITS = ["S", "H", "D", "C"]
SUIT_SYMBOLS = {"S": "♠", "H": "♥", "D": "♦", "C": "♣"}
LOW_RANKS = ["2", "3", "4", "5", "6", "7"]
HIGH_RANKS = ["9", "10", "J", "Q", "K", "A"]

SET_NAMES = [f"low {s}" for s in SUITS] + [f"high {s}" for s in SUITS] + ["8s+jokers"]


def _build_names():
    names = []
    for s in SUITS:
        names += [r + SUIT_SYMBOLS[s] for r in LOW_RANKS]
    for s in SUITS:
        names += [r + SUIT_SYMBOLS[s] for r in HIGH_RANKS]
    names += ["8" + SUIT_SYMBOLS[s] for s in SUITS] + ["JkR", "JkB"]
    return names


CARD_NAMES = _build_names()
_ALIASES = {}
for _i, _n in enumerate(CARD_NAMES):
    plain = _n
    for s, sym in SUIT_SYMBOLS.items():
        plain = plain.replace(sym, s)
    _ALIASES[plain.upper()] = _i
    _ALIASES[_n.upper()] = _i
_ALIASES.update({"JR": 52, "JB": 53, "RJ": 52, "BJ": 53})


def card_set(c: int) -> int:
    return c // SET_SIZE


def set_cards(s: int) -> range:
    return range(s * SET_SIZE, (s + 1) * SET_SIZE)


def parse_card(text: str) -> int:
    """Parse '10H', 'qs', '8D', 'JkR' ... into a card index (raises KeyError)."""
    return _ALIASES[text.strip().upper()]


def team_of(seat: int) -> int:
    """Seats alternate around the table: team 0 = seats 0,2,4; team 1 = 1,3,5."""
    return seat % 2


def relative_order(seat: int):
    """Seats listed from `seat`'s point of view: [self, teammate, teammate, opp, opp, opp]."""
    return [seat, (seat + 2) % 6, (seat + 4) % 6, (seat + 1) % 6, (seat + 3) % 6, (seat + 5) % 6]


def to_relative(seat: int):
    """abs seat -> relative index (0 self, 1-2 teammates, 3-5 opponents) from `seat`'s view."""
    order = relative_order(seat)
    rel = [0] * 6
    for i, s in enumerate(order):
        rel[s] = i
    return rel
