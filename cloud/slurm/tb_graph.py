#!/usr/bin/env python3
"""Which tablebases exist, and which smaller ones each needs first.

A capture or promotion leads to a different endgame, so that table must be solved
earlier. KRPKR needs 11 others: KRKP, KRPK, KRKR (captures), KQRKR ... (promotions)
and KQRK ... (capturing while promoting).

    tb_graph.py              list all tables up to 5 pieces, in a valid order
    tb_graph.py --men 4      only up to 4 pieces
    tb_graph.py KRPKR        only what KRPKR needs, then KRPKR
"""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import combinations_with_replacement
from math import comb

PIECES = "QRBNP"


def name_of(white, black):
    """KQKR and KRKQ are one endgame with the colours swapped; keep one name."""
    def side(s):
        return "".join(sorted(s, key=PIECES.index))

    def rank(s):
        return (-len(s), [PIECES.index(c) for c in s])

    a, b = sorted((side(white), side(black)), key=rank)
    return "K" + a + "K" + b


def sides(name):
    white, black = name[1:].split("K")
    return white, black


def all_tables(max_men):
    return {name_of(w, b)
            for extras in range(1, max_men - 1)
            for n in range(extras + 1)
            for w in combinations_with_replacement(PIECES, extras - n)
            for b in combinations_with_replacement(PIECES, n)}


@lru_cache(None)
def needs(name):
    """Tables one move away. Bare kings are left out: always a draw."""
    out = set()
    for mover, other in (sides(name), sides(name)[::-1]):
        captured = [other[:i] + other[i + 1:] for i in range(len(other))]
        after = [(mover, o) for o in captured]
        if "P" in mover:
            for piece in "QRBN":
                promoted = mover.replace("P", piece, 1)
                after += [(promoted, o) for o in [other] + captured]
        out |= {name_of(m, o) for m, o in after}
    return frozenset(out - {"KK"})


def with_needs(names):
    out, stack = set(), list(names)
    while stack:
        t = stack.pop()
        if t not in out:
            out.add(t)
            stack += needs(t)
    return out


def positions(name):
    """Entries in the table (CombIndex / PawnIndex), used as the size of the job."""
    white, black = sides(name)
    pw, pb = white.count("P"), black.count("P")
    if pw + pb:
        # Mirror pairs of pawn placements, plus the ones that are their own mirror.
        placements = comb(48, pw) * comb(48 - pw, pb)
        own_mirror = comb(24, pw // 2) * comb(24 - pw // 2, pb // 2) if pw % 2 == pb % 2 == 0 else 0
        total = (placements + own_mirror) // 2 * 3612
    else:
        total = 462
    free = 62 - pw - pb
    for side in (white, black):
        for count in Counter(side.replace("P", "")).values():
            total *= comb(free, count)
            free -= count
    return total * 2


def order_and_priority(tables):
    """Tables in a valid order, and a priority for each (higher runs first).

    The priority is the amount of work on the longest chain that starts at the
    table. Delaying the head of the longest chain delays the whole run, so those go
    first. A table always outranks everything that waits for it.
    """
    chain = {}
    waiting = {t: [u for u in tables if t in needs(u)] for t in tables}

    def longest(t):
        if t not in chain:
            chain[t] = positions(t) + max((longest(u) for u in waiting[t]), default=0)
        return chain[t]

    order = sorted(tables, key=lambda t: (-longest(t), t))
    return order, {t: len(order) - i for i, t in enumerate(order)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tables", nargs="*")
    ap.add_argument("--men", type=int, default=5)
    args = ap.parse_args()
    chosen = with_needs(name_of(*sides(t)) for t in args.tables) if args.tables else all_tables(args.men)
    for t in order_and_priority(chosen)[0]:
        print(t, *sorted(needs(t)))
