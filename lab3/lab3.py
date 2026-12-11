"""ЛР 3. Классификация филиалов по двенадцати месячным выручкам.
Python 3.10+, только стандартная библиотека. См. README.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter
from dataclasses import dataclass, fields
from fractions import Fraction
from operator import attrgetter, itemgetter
from pathlib import Path

HOME = Path(__file__).resolve().parent
SOURCE, RESULTS = HOME / "data" / "branches.txt", HOME / "results"
BY_NAME = attrgetter("name")
LABELS = ["отвратительные", "плохие", "средние", "хорошие", "отличные"]
MONTHS = ["Янв", "Фев", "Мар", "Апр", "Май", "Июн", "Июл", "Авг", "Сен", "Окт", "Ноя", "Дек"]
KS = (1, 3, 5, 7, 11, 15)
SEED = 73103
EXAMPLE = [162, 169, 185, 174, 191, 197, 190, 210, 214, 207, 222, 228]


@dataclass(frozen=True)
class Branch:
    name: str
    monthly: tuple
    V: float
    S: float
    T: float
    R: float
    label: str

    def plain(self):
        return {f.name: getattr(self, f.name) for f in fields(Branch)}

def classify_rating(r):
    for upper, label in zip((0, 30, 50), LABELS):
        if r < upper:
            return label
    return LABELS[3] if r <= 100 else LABELS[4]

def make_branch(name, values):
    if not name or len(name.split()) != 1:
        raise ValueError("Название должно быть одним непустым полем.")
    if len(values) != 12:
        raise ValueError(f"{name}: ожидаются 12 месячных значений, получено {len(values)}.")
    try:
        vals = tuple(Fraction(str(v).replace(",", ".")) for v in values)
    except (ValueError, ZeroDivisionError, OverflowError) as e:
        raise ValueError(f"{name}: нужны конечные числовые значения.") from e
    if any(x < 0 for x in vals):
        raise ValueError(f"{name}: выручка не может быть отрицательной.")
    diff = [b - a for a, b in zip(vals, vals[1:])]
    v, s, t = sum(vals) / 12, sum(map(abs, diff)) / 11, vals[-1] - vals[0]
    r = (v + 2 * s + 2 * t) / 5
    # Метка вычисляется до округления, по точным рациональным числам.
    return Branch(name, tuple(int(x) if x.denominator == 1 else float(x) for x in vals),
                  *map(float, (v, s, t, r)), classify_rating(r))

def generate(n, seed):
    """Один закон для всех филиалов: класс не используется при генерации."""
    g = random.Random(seed)
    rows = []
    for i in range(1, n + 1):
        level, slope = g.uniform(90, 370), g.uniform(-22, 24)
        amp, phase, noise = g.uniform(0, 36), g.uniform(0, 2 * math.pi), g.uniform(2, 17)
        monthly = [max(1, round(level + slope*(m - 5.5) + amp*math.sin(2*math.pi*m/12+phase)
                                + g.gauss(0, noise))) for m in range(12)]
        rows.append(make_branch(f"Филиал_{i:04d}", monthly))
    return rows

def write_source(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for b in rows:
            print(b.name, *b.monthly, file=f)

def read_source(path):
    rows = {}
    with path.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if not (parts := line.split()):
                continue
            name, *values = parts
            if name in rows:
                raise ValueError(f"Строка {i}: повтор названия {name}.")
            try:
                rows[name] = make_branch(name, values)
            except ValueError as e:
                raise ValueError(f"Строка {i}: {e}") from e
    if not rows:
        raise ValueError("Во входном файле нет строк данных.")
    return list(rows.values())

def stratified_split(rows, seed):
    g, train, test = random.Random(seed), [], []
    for label, group in shuffled_classes(rows, g):
        if len(group) < 7:
            raise ValueError(f"Для 5-кратной проверки и теста нужно ≥7 примеров класса «{label}».")
        ntest = max(1, round(0.2 * len(group)))
        test.extend(group[:ntest])
        train.extend(group[ntest:])
    return sorted(train, key=BY_NAME), sorted(test, key=BY_NAME)

def shuffled_classes(rows, rng):
    for label in LABELS:
        group = [b for b in rows if b.label == label]
        rng.shuffle(group)
        yield label, group

def validation_folds(train, seed):
    folds = [[] for _ in range(5)]
    for _, group in shuffled_classes(train, random.Random(seed)):
        for i, b in enumerate(group):
            folds[i % len(folds)].append(b)
    return folds

def nearest(train, monthly, max_k):
    """Расчёт использует только 12 координат. ID нужен только для разрешения равных расстояний."""
    if not 1 <= max_k <= len(train) or len(monthly) != 12:
        raise ValueError("Неверное число соседей или признаков.")
    distances = [(sum((x-y)**2 for x, y in zip(monthly, b.monthly)), b.name, b.label) for b in train]
    return [(math.sqrt(d2), name, label) for d2, name, label in sorted(distances)[:max_k]]

def vote(neighbors):
    counts = Counter(label for _, _, label in neighbors)
    # Counter хранит порядок: при ничьей побеждает ближайший представитель.
    return max(counts, key=counts.__getitem__)

def tuning(train, seed):
    folds = validation_folds(train, seed)
    correct = {k: 0 for k in KS}
    for i, valid in enumerate(folds):
        fit = [b for j, fold in enumerate(folds) if j != i for b in fold]
        for b in valid:
            ns = nearest(fit, b.monthly, max(KS))
            for k in KS:
                correct[k] += int(vote(ns[:k]) == b.label)
    k = min(KS, key=lambda n: (-correct[n], n))
    return k, [dict(k=n, correct=c, n=len(train), accuracy=c/len(train)) for n, c in correct.items()]

def predict_example(train, b, k):
    ns = nearest(train, b.monthly, k)
    votes = dict(Counter(lab for _, _, lab in ns))
    return dict(b.plain(), prediction=max(votes, key=votes.__getitem__), neighbors=[
        dict(name=name, label=lab, distance=d) for d, name, lab in ns], votes=votes)

def run_experiment(rows, seed):
    train, test = stratified_split(rows, seed+1)
    k, cv = tuning(train, seed+2)
    predictions = [predict_example(train, b, k) for b in test]
    pairs = Counter((d["label"], d["prediction"]) for d in predictions)
    cm = [[pairs[actual, predicted] for predicted in LABELS] for actual in LABELS]
    correct = sum(pairs[label, label] for label in LABELS)
    per_class = []
    for i, lab in enumerate(LABELS):
        tp, true_n, pred_n = cm[i][i], sum(cm[i]), sum(row[i] for row in cm)
        pr, re = tp/pred_n if pred_n else 0.0, tp/true_n if true_n else 0.0
        per_class.append(dict(label=lab, precision=pr, recall=re, f1=2*pr*re/(pr+re) if pr+re else 0.0, support=true_n))
    distribution = {name: Counter(b.label for b in part)
                    for name, part in zip(("all", "train", "test"), (rows, train, test))}
    majority = max(LABELS, key=distribution["train"].__getitem__)
    ranked = sorted(rows, key=lambda b: (-b.R,b.name))
    # Иллюстративный тестовый пример выбран после оценки: первый по ID верный с несогласными соседями;
    # критерий выбора не участвует ни в подборе k, ни в оценке.
    example = next((d for d in predictions if d["prediction"]==d["label"] and len(d["votes"])>1), predictions[0])
    new = predict_example(train, make_branch("Новый_филиал", EXAMPLE), k)
    metrics = dict(seed=seed, n=len(rows), train_n=len(train), test_n=len(test), labels=LABELS,
        distribution={name: [counts[label] for label in LABELS] for name, counts in distribution.items()},
        k=k,cv=cv,confusion=cm,correct=correct,accuracy=correct/len(test),baseline_label=majority,
        baseline_accuracy=distribution["test"][majority]/len(test),
        macro_f1=sum(d["f1"] for d in per_class)/len(LABELS),per_class=per_class,
        best=ranked[0].plain(),worst=ranked[-1].plain(),new_example=new,test_example=example,
        mistakes=[{key:d[key] for key in ("name","R","label","prediction")} for d in predictions if d["label"]!=d["prediction"]])
    return train,test,predictions,ranked,metrics

def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(header)
        w.writerows(rows)

def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n",encoding="utf-8")

def save_outputs(out, train, test, pred, ranked, m):
    out.mkdir(parents=True, exist_ok=True)
    stats = ("V", "S", "T", "R")
    indicators = [tuple(round(x, 6) for x in row) for row in map(attrgetter(*stats), ranked)]
    write_csv(out/"branches_full.csv", ["Название", *MONTHS, *stats, "Класс"],
              ([b.name, *b.monthly, *row, b.label] for b, row in zip(ranked, indicators)))
    write_csv(out/"indicators.csv", ["Название", *stats],
              ([b.name, *row] for b, row in zip(ranked, indicators)))
    write_csv(out/"ranking.csv",["Название","Рейтинг"],([b.name, row[-1]] for b, row in zip(ranked, indicators)))
    write_csv(out/"split.csv",["Название","Выборка","Эталон"],
              ([b.name,s,b.label] for s,part in (("train",train),("test",test)) for b in part))
    write_csv(out/"selection.csv",["k","Верно","Всего","Доля верных"],map(itemgetter("k", "correct", "n", "accuracy"), m["cv"]))
    write_csv(out/"predictions.csv",["Название","Эталон","Прогноз","Верно","R"],
              ([d["name"],d["label"],d["prediction"],int(d["label"]==d["prediction"]),round(d["R"],6)] for d in pred))
    write_csv(out/"confusion.csv",["Факт / прогноз",*LABELS],([label,*row] for label,row in zip(LABELS,m["confusion"])))
    write_csv(out/"neighbors.csv",["Пример","Номер","Сосед","Класс соседа","Расстояние"],
              ([d["name"],i,n["name"],n["label"],round(n["distance"],6)] for d in [*pred,m["new_example"]]
               for i,n in enumerate(d["neighbors"],1)))
    dump(out/"metrics.json",m)
    # Только обучающие выручки и обучающие метки. Тест и S/T/R модели не нужны.
    dump(out/"model.json",{"k":m["k"],"months":MONTHS,"train":[{"name":b.name,"monthly":b.monthly,"label":b.label} for b in train]})

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command")
    run = sub.add_parser("run",help="полный эксперимент и выгрузки CSV")
    run.add_argument("--seed",type=int,default=SEED)
    run.add_argument("--n",type=int,default=640,help="число генерируемых строк")
    run.add_argument("--input",type=Path,help="вместо генератора читать свой файл")
    run.add_argument("--data",type=Path,default=SOURCE,help="куда записать сгенерированные строки")
    run.add_argument("--out",type=Path,default=RESULTS)
    rank = sub.add_parser("rank",help="показать рейтинг без повторного обучения")
    rank.add_argument("--input",type=Path,default=SOURCE)
    rank.add_argument("--limit",type=int,help="показать только первые N строк; по умолчанию все")
    new = sub.add_parser("predict",help="предсказать класс для нового филиала")
    new.add_argument("months",nargs=12,help="12 неотрицательных выручек в тыс. руб.")
    new.add_argument("--model",type=Path,default=RESULTS/"model.json")
    args=p.parse_args(argv if argv is not None else (sys.argv[1:] or ["run"]))
    if args.command == "predict":
        # Правильный класс нового объекта не применяется при голосовании.
        b = make_branch("Новый_филиал",args.months)
        model = json.loads(args.model.read_text(encoding="utf-8"))
        train = [Branch(x["name"], tuple(x["monthly"]), 0, 0, 0, 0, x["label"]) for x in model["train"]]
        d = predict_example(train, b, model["k"])
        print("Прогноз k-NN:",d["prediction"])
        print("Соседи (расстояние | имя | класс):")
        for n in d["neighbors"]: print(f"  {n['distance']:.3f} | {n['name']} | {n['label']}")
        print(f"Проверка по формуле (после прогноза): R = {b.R:.4f}; {b.label}.")
    elif args.command == "rank":
        ranked = sorted(read_source(args.input),key=lambda b:(-b.R,b.name))
        if args.limit is not None and args.limit < 1:
            raise ValueError("Лимит должен быть положительным.")
        print(f"{'Место':>5}  {'Название':<20} {'V':>9} {'S':>9} {'T':>9} {'R':>10}   Класс")
        for i,b in enumerate(ranked[:args.limit],1):
            print(f"{i:5}  {b.name:<20} {b.V:9.2f} {b.S:9.2f} {b.T:9.2f} {b.R:10.3f}   {b.label}")
        print(f"Лучший: {ranked[0].name}. Худший: {ranked[-1].name}. Всего: {len(ranked)}.")
    elif args.command == "run":
        if args.input is None:
            if args.n < 35: raise ValueError("Недостаточно строк для пяти классов и 5-кратной проверки.")
            write_source(args.data,generate(args.n,args.seed))
        train, test, pred, ranked, m = run_experiment(read_source(args.input or args.data), args.seed)
        save_outputs(args.out, train, test, pred, ranked, m)
        print(f"Филиалов: {m['n']}; обучение: {m['train_n']}; тест: {m['test_n']}; k={m['k']}")
        print(f"Верно: {m['correct']}/{m['test_n']} ({m['accuracy']:.2%}); macro-F1: {m['macro_f1']:.3f}")
        for title,b in (("Лучший",ranked[0]),("Худший",ranked[-1])): print(f"{title}: {b.name}, R={b.R:.3f}, класс «{b.label}».")
        print(f"Новый филиал: {m['new_example']['prediction']}. Результаты: {args.out}")
    else:
        p.print_help()

if __name__ == "__main__":
    try:
        main()
    except (ValueError,OSError) as exc:
        print(f"Ошибка: {exc}",file=sys.stderr)
        sys.exit(2)
