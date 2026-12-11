
"""Сравнение расстояний k-NN на исходном разбиении ЛР №3.

Из корня проекта: python -m lab3.distance_study
Масштабы и гиперпараметры определяются только на обучающей части.
"""
import argparse
import json
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import mean, pvariance

if __package__:
    from . import lab3 as L
else:
    import lab3 as L

THRESHOLDS = (0, 30, 50, 100)
LEVEL_WEIGHTS = (0.25, 0.5, 0.75)


def encode(branch):
    return branch.V, tuple(x - branch.V for x in branch.monthly)


def scales(rows):
    levels, shapes = zip(*(encode(b) for b in rows))
    return pvariance(levels) or 1.0, mean(map(pvariance, zip(*shapes))) or 1.0


def shaped_neighbors(fit, query, scale, w, k):
    v, shape = encode(query)
    var_v, var_shape = scale
    ranked = []
    for b in fit:
        other_v, other_shape = encode(b)
        level = (v - other_v) ** 2 / var_v
        profile = sum((x - y) ** 2 for x, y in zip(shape, other_shape)) / (12 * var_shape)
        ranked.append((w * level + (1 - w) * profile, b.name, b.label))
    return sorted(ranked)[:k]  # Квадрат расстояния сохраняет порядок соседей.


def tune_shape(train):
    grid = dict.fromkeys(product(LEVEL_WEIGHTS, L.KS), 0)
    folds = L.validation_folds(train, L.SEED + 2)
    for i, valid in enumerate(folds):
        fit = [b for j, fold in enumerate(folds) if j != i for b in fold]
        scale = scales(fit)
        for b in valid:
            for w in LEVEL_WEIGHTS:
                neighbors = shaped_neighbors(fit, b, scale, w, max(L.KS))
                for k in L.KS:
                    grid[w, k] += L.vote(neighbors[:k]) == b.label
    w, k = min(grid, key=lambda p: (-grid[p], p[1], abs(p[0] - 0.5), p[0]))
    return w, k, [dict(weight=w0, k=k0, correct=score, n=len(train))
                  for (w0, k0), score in grid.items()]


def exact_rating(branch):
    vals = list(map(Fraction, branch.monthly))
    return (sum(vals) / 12 + 2 * sum(abs(y - x) for x, y in zip(vals, vals[1:])) / 11
            + 2 * (vals[-1] - vals[0])) / 5


def evaluate(rows, key, k, cv):
    pairs = Counter((r["true"], r[key]) for r in rows)
    f1 = []
    for label in L.LABELS:
        denom = sum(n for (a, b), n in pairs.items() if a == label) + sum(
            n for (a, b), n in pairs.items() if b == label)
        f1.append(2 * pairs[label, label] / denom if denom else 0.0)

    def errors(items):
        return dict(n=len(items), errors=sum(r["true"] != r[key] for r in items))

    correct = sum(pairs[label, label] for label in L.LABELS)
    return dict(k=k, cv=cv, correct=correct, accuracy=correct / len(rows), macro_f1=mean(f1),
                near=errors([r for r in rows if r["near"]]), far=errors([r for r in rows if not r["near"]]),
                by_threshold={str(t): errors([r for r in rows if r["near"] and r["threshold"] == t])
                              for t in THRESHOLDS})


def study():
    train, test = L.stratified_split(L.read_source(L.SOURCE), L.SEED + 1)
    raw_k, raw_cv = L.tuning(train, L.SEED + 2)
    weight, k, cv = tune_shape(train)
    scale = scales(train)
    rows = []
    for b in test:
        assert all(isinstance(value, int) for value in b.monthly), "Ожидаются исходные целые выручки"
        rating = exact_rating(b)
        assert L.classify_rating(rating) == b.label
        threshold = min(THRESHOLDS, key=lambda t: abs(rating - t))
        gap = abs(rating - threshold)
        raw_pred = L.vote(L.nearest(train, b.monthly, raw_k))
        shape_pred = L.vote(shaped_neighbors(train, b, scale, weight, k))
        rows.append(dict(name=b.name, rating=str(rating), threshold=threshold, gap=str(gap),
                         near=gap <= 5, true=b.label, raw=raw_pred, level_shape=shape_pred))
    out = dict(seed=L.SEED, train_n=len(train), test_n=len(test), thresholds=THRESHOLDS, boundary_radius=5,
               raw=evaluate(rows, "raw", raw_k, raw_cv),
               level_shape=dict(weight=weight, level_variance=scale[0], shape_variance=scale[1],
                                **evaluate(rows, "level_shape", k, cv)))
    return out, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=L.RESULTS / "distance_study")
    args = parser.parse_args()
    summary, rows = study()
    args.out.mkdir(parents=True, exist_ok=True)
    L.dump(args.out / "summary.json", summary)
    L.write_csv(args.out / "predictions.csv", list(rows[0]), (r.values() for r in rows))
    for label in ("raw", "level_shape"):
        m = summary[label]
        print(f"{label}: k={m['k']}, {m['correct']}/{summary['test_n']} ({m['accuracy']:.2%}), "
              f"macro-F1 {m['macro_f1']:.3f}; около границ {m['near']}; вне {m['far']}")


if __name__ == "__main__":
    main()

