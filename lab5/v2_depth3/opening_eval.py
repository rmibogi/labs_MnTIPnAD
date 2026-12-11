"""Sensitivity check: frozen depth-3 players on reproducible legal openings."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

if __package__:
    from . import lab5 as e
else:
    import lab5 as e

OPENING_SEED = 710191
GAME_SEED = 2790011
OPENING_PLIES = 4
N_OPENINGS = 80

def opening_pool(number):
    """Generate distinct snapshots after four uniformly sampled legal turns."""
    rand = random.Random(OPENING_SEED)
    pool = {}
    while len(pool) < number:
        white, black, color = e.WHITE, e.BLACK, 1
        path = []
        for _ in range(OPENING_PLIES):
            legal = e.turns(*e.sides(white, black, color))
            if not legal:
                break
            m = rand.choice(legal)
            path.append(e.notation(m))
            white, black = e.sides(m.own, m.enemy, color)
            color *= -1
        else:
            if e.turns(*e.sides(white, black, color)):
                pool.setdefault((white, black, color), path)
    return list(pool.items())

def verify_diverse(out):
    out.mkdir(parents=True, exist_ok=True)
    weights = e.load_weights()
    zero = [0.0] * len(weights)
    openings, rows = [], []
    signatures = {color: set() for color in ("white", "black")}
    for i, (board, path) in enumerate(opening_pool(N_OPENINGS), 1):
        white, black, color = board
        openings.append(dict(opening=i, path=" | ".join(path), white_bits_hex=hex(white),
                             black_bits_hex=hex(black), side_to_move="white" if color==1 else "black"))
        for side in (1, -1):
            seed = GAME_SEED + 2*(i-1) + int(side == -1)
            row, log = e.paired_result("opening", i, weights, zero, side, seed, 3, board, annotate=True)
            rows.append(row)
            signatures[row["bot_color"]].add((board, tuple(r[2] for r in log)))
    e.write_csv(out/"openings.csv", openings)
    e.write_csv(out/"paired_games.csv", rows)
    facts = {
        "role": "exploratory sensitivity check, separate from the primary fixed initial layout",
        "openings": N_OPENINGS, "opening_plies": OPENING_PLIES,
        "opening_seed": OPENING_SEED, "game_seed": GAME_SEED,
        "rules": "Uniformly sample each legal full turn for four plies; skip terminal or duplicate positions. "
                 "Each snapshot starts a fresh repetition history and turn count.",
        "agent_depth": 3, "opponent_depth": 3,
        "games_per_variant": len(rows),
        "after_distinct_opening_trajectory": {key:len(val) for key,val in signatures.items()},
        "before_vs_after": e.aggregate(rows),
    }
    e.dump(out/"evaluation.json", facts)
    print(json.dumps(facts, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=e.OUT/"opening_robustness")
    verify_diverse(parser.parse_args().out)
