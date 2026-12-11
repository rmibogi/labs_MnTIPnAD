
"""Paired depth-2 vs depth-3 agent comparison against fixed depth-3 minimax."""
import argparse
import hashlib
import json
import platform
import random
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter_ns

if __package__:
    from . import lab5 as e, opening_eval as openings
else:
    import lab5 as e
    import opening_eval as openings


DEPTHS = (2, 3)
OPPONENT_DEPTH = 3
CACHES = (e.turns, e.ranked_turns, e.learned_value, e.minimax_options, e.feats, e.planned_options)


def run_game(weights, bot, seed, depth, start):
    """Mirror the existing seeded game protocol but keep opponent depth fixed."""
    agent_rng, fixed_rng = random.Random(2 * seed), random.Random(2 * seed + 1)
    white, black, color = start
    seen = Counter({start: 1})
    plies = 0
    while True:
        own, enemy = e.sides(white, black, color)
        reason = e.game_end(own, enemy, seen[(white, black, color)], plies, e.turns(own, enemy))
        if reason:
            outcome = (color if own else -color) * bot if reason == "elimination" else 0
            return outcome, reason, plies
        if color == bot:
            move = agent_rng.choice(e.planned_options(weights, own, enemy, depth))
        else:
            move = fixed_rng.choice(e.minimax_options(own, enemy, OPPONENT_DEPTH))
        white, black = e.sides(move.own, move.enemy, color)
        color = -color
        plies += 1
        seen[(white, black, color)] += 1


def first_choice_board(start, bot, seed):
    """Same first decision position for the two depths, even when bot is second."""
    white, black, color = start
    own, enemy = e.sides(white, black, color)
    if color == bot:
        return own, enemy
    move = random.Random(2 * seed + 1).choice(e.minimax_options(own, enemy, OPPONENT_DEPTH))
    if not e.turns(move.enemy, move.own):
        return None
    return move.enemy, move.own


def cold_choice_ns(weights, board, depth, seed):
    """Time one full agent choice, excluding RNG creation and cache clearing."""
    rng = random.Random(2 * seed)
    for cache in CACHES:
        cache.cache_clear()
    begin = perf_counter_ns()
    rng.choice(e.planned_options(weights, *board, depth))
    return perf_counter_ns() - begin


def run(out, number):
    out.mkdir(parents=True, exist_ok=True)
    weights = tuple(e.load_weights())
    pool = openings.opening_pool(number)
    rows, timings = [], []
    for i, (start, path) in enumerate(pool, 1):
        for bot in (1, -1):
            seed = openings.GAME_SEED + 2 * (i - 1) + (bot == -1)
            outcomes = {depth: run_game(weights, bot, seed, depth, start) for depth in DEPTHS}
            rows.append(dict(opening=i, path=" | ".join(path), bot_color="white" if bot == 1 else "black",
                             seed=seed, before=outcomes[2][0], after=outcomes[3][0],
                             end_d2=outcomes[2][1], end_d3=outcomes[3][1],
                             plies_d2=outcomes[2][2], plies_d3=outcomes[3][2]))
        if i % 10 == 0:
            print(f"Games: {i}/{number} openings", flush=True)
    for i, (start, _) in enumerate(pool, 1):
        for bot in (1, -1):
            seed = openings.GAME_SEED + 2 * (i - 1) + (bot == -1)
            board = first_choice_board(start, bot, seed)
            if board is None:
                continue
            order = DEPTHS if (i + (bot == -1)) % 2 else tuple(reversed(DEPTHS))
            times = {depth: cold_choice_ns(weights, board, depth, seed) for depth in order}
            timings.append(dict(opening=i, bot_color="white" if bot == 1 else "black",
                                seed=seed, own_hex=hex(board[0]), enemy_hex=hex(board[1]),
                                timing_order="/".join(map(str, order)), d2_ns=times[2], d3_ns=times[3]))
    e.write_csv(out / "paired_games.csv", rows)
    e.write_csv(out / "cold_choices.csv", timings)
    stats = e.aggregate(rows)
    facts = {
        "agent_depths": DEPTHS, "fixed_opponent_depth": OPPONENT_DEPTH,
        "openings": number, "opening_plies": openings.OPENING_PLIES,
        "opening_seed": openings.OPENING_SEED, "game_seed": openings.GAME_SEED,
        "model_sha256": hashlib.sha256((e.OUT / "model.json").read_bytes()).hexdigest(),
        "protocol": "Same frozen model, opening, bot color and seeds; game caches may warm between games.",
        "results_by_color": {k: {"d2": v["before"], "d3": v["after"], "depth_gain_pp": v["gain_pp"]}
                             for k, v in stats.items()},
        "paired_win_indicator": dict(
            improved=sum(r["after"] == 1 and r["before"] != 1 for r in rows),
            worsened=sum(r["before"] == 1 and r["after"] != 1 for r in rows),
        ),
        "timing_protocol": "First agent choice on identical board for both depths; cold engine caches per "
                           "measurement; alternating order; RNG construction and cache clearing excluded; "
                           "each paired board counted once per opening and agent color.",
        "timed_boards_per_depth": len(timings),
        "median_choice_ms": {f"d{d}": median(r[f"d{d}_ns"] for r in timings) / 1e6 for d in DEPTHS},
        "python": platform.python_version(), "system": platform.system(), "arch": platform.machine(),
    }
    e.dump(out / "evaluation.json", facts)
    print(json.dumps(facts, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=e.OUT / "fixed_opponent_depth3")
    parser.add_argument("--openings", type=int, default=openings.N_OPENINGS)
    args = parser.parse_args()
    if args.openings < 1:
        parser.error("--openings must be positive")
    run(args.out, args.openings)
