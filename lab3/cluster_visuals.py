
"""Наглядное сравнение групп ЛР №3: python -m lab3.cluster_visuals."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

if __package__:
    from . import distance_study as distance, lab3 as L, method_comparison as C
else:
    import distance_study as distance
    import lab3 as L
    import method_comparison as C


METHODS = ("direct", "raw", "level_shape", "kmeans")
TITLES = ("Классы по рейтингу", "k-NN: исходное расстояние",
          "k-NN: уровень и форма ряда", "Кластеры K-means")
COLORS = ("#A63429", "#BB6B10", "#65528B", "#20765B", "#225E91")
MARKERS = ("o", "s", "^", "D", "P")


def silhouette(matrix, ids):
    scores = []
    for i, own in enumerate(ids):
        same = ids == own
        if same.sum() == 1:
            scores.append(0.0)
            continue
        a = matrix[i, same].sum() / (same.sum() - 1)
        b = min(matrix[i, ids == other].mean() for other in np.unique(ids) if other != own)
        scores.append((b - a) / max(a, b) if max(a, b) else 0.0)
    return float(np.mean(scores))


def evaluate(source):
    stats = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    with (source / "predictions.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file, delimiter=";"))
    train, test = L.stratified_split(L.read_source(L.SOURCE), L.SEED + 1)
    assert [b.name for b in test] == [r["name"] for r in rows]
    fit = np.array([b.monthly for b in train], dtype=float)
    points = np.array([b.monthly for b in test], dtype=float)
    means = fit.mean(axis=0)
    _, singular, loadings = np.linalg.svd(fit - means, full_matrices=False)
    basis = loadings[:2].copy()
    for v in basis:
        if v[np.argmax(np.abs(v))] < 0:
            v *= -1
    explained = 100 * singular[:2] ** 2 / (singular ** 2).sum()
    points2 = (points - means) @ basis.T
    metric = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    raw_k = L.tuning(train, L.SEED + 2)[0]
    w, k, _ = distance.tune_shape(train)
    scale = distance.scales(train)
    fitted_ids = {
        "direct": [b.label for b in train],
        "raw": [L.vote(L.nearest(train, b.monthly, raw_k)) for b in train],
        "level_shape": [L.vote(distance.shaped_neighbors(train, b, scale, w, k)) for b in train],
    }
    # For interpretation, each group's centroid comes only from training data.
    # Training labels are predictions for both k-NN variants; no test points
    # are used to make these centroids or the projection.
    centers = {method: np.array([fit[np.array(ids) == label].mean(axis=0) for label in L.LABELS])
               for method, ids in fitted_ids.items()}
    centers["kmeans"] = np.asarray(stats["centers"])
    assignments = {method: np.array([L.LABELS.index(r[method]) for r in rows])
                   if method != "kmeans" else np.array([int(r["cluster"]) - 1 for r in rows])
                   for method in METHODS}
    qualities = {}
    for method, ids in assignments.items():
        assert set(ids) == set(range(5))
        errors = points - centers[method][ids]
        qualities[method] = dict(silhouette=silhouette(metric, ids),
                                 rmse_from_training_center=float(np.sqrt((errors**2).mean())),
                                 group_sizes=np.bincount(ids).tolist())
    details = dict(test_n=len(rows), train_n=len(train), pca_variance_pct=explained.tolist(),
                   silhouette_space="12 raw monthly revenues; test samples in their assigned groups",
                   rmse_space="12 raw monthly revenues; training centroids; thousands of RUB per month",
                   methods=qualities)
    return details, points2, assignments, (centers["kmeans"] - means) @ basis.T


def plot(out, details, points, assignments, k_centers):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.labelcolor": "#2b3038",
                         "axes.edgecolor": "#8f969f", "xtick.color": "#505861", "ytick.color": "#505861",
                         "savefig.facecolor": "white"})
    fig, grid = plt.subplots(2, 2, figsize=(7.1, 6.05), sharex=True, sharey=True)
    fig.subplots_adjust(left=.145, right=.985, bottom=.19, top=.93, wspace=.12, hspace=.30)
    for ax, method, title in zip(grid.flat, METHODS, TITLES):
        for i, (color, marker) in enumerate(zip(COLORS, MARKERS)):
            selected = assignments[method] == i
            ax.scatter(*points[selected].T, s=22, marker=marker, c=color, edgecolors="white",
                       linewidths=.38, alpha=.9, zorder=3)
        if method == "kmeans":
            ax.scatter(*k_centers.T, marker="x", s=33, c="#15191d", linewidths=1.2, zorder=4)
            for i, (x, y) in enumerate(k_centers, 1):
                ax.annotate(str(i), (x, y), xytext=(3, 5), textcoords="offset points", fontsize=9,
                            weight="bold", color="#141b24", zorder=5)
        score = details["methods"][method]["silhouette"]
        ax.set_title(f"{title}\nСилуэт {score:.3f}".replace(".", ","), fontsize=11, loc="left")
        ax.grid(True, color="#e3e7ed", linewidth=.6, zorder=0)
        ax.tick_params(labelsize=9, length=3)
        ax.spines[['top','right']].set_visible(False)
    a, b = [f"{v:.1f}".replace(".", ",") for v in details["pca_variance_pct"]]
    fig.supxlabel(f"Главная компонента 1  ({a} %)", y=.133, fontsize=11)
    fig.supylabel(f"Главная компонента 2  ({b} %)", x=.024, fontsize=11)
    keys = [Line2D([0],[0], marker=m, linestyle="", color=c, markersize=6.5, label=l)
            for l,c,m in zip(L.LABELS, COLORS, MARKERS)]
    fig.legend(handles=keys, loc="lower center", bbox_to_anchor=(.5,.047), ncol=5,
               frameon=False, handletextpad=.3, columnspacing=.9, fontsize=9)
    fig.text(.5,.026,"В K-means цвет обозначает номер кластера, × – центр.", ha="center",
             va="bottom", fontsize=9, color="#39434d")
    fig.savefig(out, dpi=250)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=L.RESULTS / "method_comparison")
    out = parser.parse_args().out
    d, xy, ids, centers = evaluate(out)
    L.dump(out / "cluster_quality.json", d)
    plot(out / "clusters.png", d, xy, ids, centers)
    print(json.dumps(d, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

