
"""ЛР №3: сравнение прямого расчёта, k-NN и K-means на одном тесте."""
import argparse
import random
from collections import Counter
from itertools import permutations
from math import comb
from pathlib import Path
from statistics import mean

if __package__:
    from . import distance_study as distance, lab3 as L
else:
    import distance_study as distance
    import lab3 as L


GROUPS, STARTS, MAX_ITER = 5, 12, 100


def squared(x, y):
    return sum((a - b) ** 2 for a, b in zip(x, y))


def group(point, centers):
    return min(range(len(centers)), key=lambda i: squared(point, centers[i]))


def fit_kmeans(points, seed):
    """K-means++ starts; choose one by training SSE, never by class labels."""
    rng = random.Random(seed)
    best = None
    for _ in range(STARTS):
        centers = [rng.choice(points)]
        while len(centers) < GROUPS:
            weights = [min(squared(p, c) for c in centers) for p in points]
            centers.append(rng.choices(points, weights=weights, k=1)[0])
        old = None
        for iteration in range(1, MAX_ITER + 1):
            ids = [group(p, centers) for p in points]
            if ids == old:
                break
            bins = [[] for _ in centers]
            for i, p in zip(ids, points):
                bins[i].append(p)
            centers = [tuple(map(mean, zip(*b))) if b else centers[i]
                       for i, b in enumerate(bins)]
            old = ids
        ids = [group(p, centers) for p in points]
        if len(set(ids)) != GROUPS:
            continue
        sse = sum(squared(p, centers[i]) for p, i in zip(points, ids))
        if best is None or sse < best[0]:
            best = sse, centers, ids, iteration
    if best is None:
        raise ValueError("Ни один запуск не дал пяти непустых кластеров.")
    return best


def contingency(cluster_ids, labels):
    counts = Counter(zip(cluster_ids, labels))
    return [[counts[i, label] for label in L.LABELS] for i in range(GROUPS)]


def adjusted_rand(matrix):
    """ARI compares partitions, not the names assigned to the clusters."""
    same_both = sum(comb(n, 2) for row in matrix for n in row)
    same_clusters = sum(comb(sum(row), 2) for row in matrix)
    same_labels = sum(comb(sum(col), 2) for col in zip(*matrix))
    pairs = comb(sum(map(sum, matrix)), 2)
    if pairs == 0:
        return 1.0
    expected = same_clusters * same_labels / pairs
    maximum = (same_clusters + same_labels) / 2
    return (same_both - expected) / (maximum - expected) if maximum != expected else 1.0


def compare():
    train, test = L.stratified_split(L.read_source(L.SOURCE), L.SEED + 1)
    reference, predictions = distance.study()
    sse, centers, train_ids, iterations = fit_kmeans([b.monthly for b in train], L.SEED)
    train_table = contingency(train_ids, [b.label for b in train])
    order = max(permutations(range(GROUPS)),
                key=lambda perm: sum(train_table[i][j] for i, j in enumerate(perm)))
    names = [L.LABELS[j] for j in order]
    test_ids = [group(b.monthly, centers) for b in test]
    test_table = contingency(test_ids, [b.label for b in test])
    for b, i, row in zip(test, test_ids, predictions):
        assert b.name == row["name"] and b.label == row["true"]
        row.update(direct=L.classify_rating(distance.exact_rating(b)), cluster=i+1,
                   kmeans=names[i])

    def summary(method, k=None):
        d = distance.evaluate(predictions, method, k, None)
        return {key: d[key] for key in ("correct", "accuracy", "macro_f1", "near", "far")}

    result = dict(train_n=len(train), test_n=len(test), seed=L.SEED, starts=STARTS,
                  max_iterations=MAX_ITER, best_iterations=iterations, training_sse=sse,
                  label_order=L.LABELS, cluster_to_label=names, centers=centers,
                  training_cluster_class=train_table, test_cluster_class=test_table,
                  test_adjusted_rand=adjusted_rand(test_table),
                  methods={m: summary(m, k) for m, k in
                           (("direct", None), ("raw", reference["raw"]["k"]),
                            ("level_shape", reference["level_shape"]["k"]), ("kmeans", GROUPS))})
    return result, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=L.RESULTS / "method_comparison")
    out = parser.parse_args().out
    result, predictions = compare()
    out.mkdir(parents=True, exist_ok=True)
    L.dump(out / "summary.json", result)
    L.write_csv(out / "predictions.csv", list(predictions[0]), (r.values() for r in predictions))
    for key, stats in result["methods"].items():
        print(f"{key}: {stats['correct']}/{result['test_n']} ({stats['accuracy']:.2%}), "
              f"macro-F1 {stats['macro_f1']:.3f}")
    print(f"K-means ARI = {result['test_adjusted_rand']:.3f}")


if __name__ == "__main__":
    main()

