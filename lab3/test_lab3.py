"""Запуск: python -B -m unittest discover -s lab3 -p "test_*.py" -v"""
import csv
import json
import math
import unittest
from collections import Counter
from fractions import Fraction

if __package__:
    from . import lab3 as L
else:
    import lab3 as L


class RatingTests(unittest.TestCase):
    def test_constant_and_thresholds(self):
        for value,lab in [(0,1),(149,1),(150,2),(249,2),(250,3),(499,3),(500,3),(501,4)]:
            with self.subTest(value=value):
                b=L.make_branch("A",[value]*12)
                self.assertEqual((b.V,b.S,b.T),(value,0,0))
                self.assertEqual(b.label,L.LABELS[lab])

    def test_growing_and_falling(self):
        v=list(range(10,121,10))
        for series,r,t,cls in [(v,61,110,3),(v[::-1],-27,-110,0)]:
            b=L.make_branch("A",series)
            self.assertEqual((65,10,t,r,L.LABELS[cls]),(b.V,b.S,b.T,b.R,b.label))

    def test_no_rounding_at_threshold(self):
        self.assertEqual(L.make_branch("A",["499,99999"]*12).label,L.LABELS[3])
        self.assertEqual(L.make_branch("A",["500.00001"]*12).label,L.LABELS[4])
        self.assertEqual(L.classify_rating(Fraction(-1,10**9)),L.LABELS[0])

    def test_closed_loop_trend(self):
        b=L.make_branch("A",[100,150,100]+[100]*9)
        self.assertEqual(b.T,0)
        self.assertAlmostEqual(b.S,100/11)

    def test_invalid_inputs(self):
        for row in [["NaN"]*12,["inf"]*12,[-1]*12,[],[1]*13]:
            with self.assertRaises(ValueError):
                L.make_branch("A",row)

    def test_input_whitespace_and_duplicate(self):
        # Проверка парсера на памяти без побочных файлов в проекте.
        from io import StringIO
        from unittest.mock import MagicMock
        def fakefile(s):
            path=MagicMock()
            path.open.side_effect=lambda **kw:StringIO(s)
            return path
        line="A  "+" \t ".join(["1,5"]*12)+" \n"
        self.assertEqual(L.read_source(fakefile(line))[0].V,1.5)
        with self.assertRaisesRegex(ValueError,"повтор"):
            L.read_source(fakefile(line*2))


class NeighborTests(unittest.TestCase):
    def test_distance_and_deterministic_tie(self):
        train=[L.make_branch("B",[1]*12),L.make_branch("A",[1]*12)]
        ns=L.nearest(train,[0]*12,2)
        self.assertEqual([x[1] for x in ns],["A","B"])
        self.assertAlmostEqual(ns[0][0],math.sqrt(12))

    def test_plurality_and_tie(self):
        self.assertEqual(L.vote([(1,"x","Б"),(2,"b","А"),(3,"a","А")]),"А")
        self.assertEqual(L.vote([(1,"a","В"),(2,"b","Б"),(3,"c","А"),
                                 (4,"d","А"),(5,"e","Б")]),"Б")


class SavedExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=L.read_source(L.HOME/"data"/"branches.txt")
        cls.train,cls.test,cls.pred,cls.ranked,cls.m=L.run_experiment(cls.rows,L.SEED)
        cls.saved=json.loads((L.HOME/"results"/"metrics.json").read_text(encoding="utf-8"))

    def test_reproducible_selection_and_metrics(self):
        for key in ["seed","cv","k","correct","confusion","distribution","per_class","macro_f1","accuracy","mistakes"]:
            self.assertEqual(self.m[key],self.saved[key])

    def test_generation_source_file_agrees(self):
        self.assertEqual(self.rows,L.generate(len(self.rows),L.SEED))

    def test_no_holdout_leakage(self):
        train={b.name for b in self.train}
        test={b.name for b in self.test}
        self.assertTrue(train.isdisjoint(test))
        self.assertEqual(train|test,{b.name for b in self.rows})
        for ex in [*self.pred,self.m["new_example"]]:
            self.assertNotIn(ex["name"],train)
            self.assertTrue(all(n["name"] in train for n in ex["neighbors"]))
            self.assertEqual(sum(ex["votes"].values()),self.m["k"])
        flat=[b.name for fold in L.validation_folds(self.train,L.SEED+2) for b in fold]
        self.assertEqual(Counter(flat),Counter(train))

    def test_confusion_and_baseline(self):
        cm=self.m["confusion"]
        self.assertEqual([sum(row) for row in cm],self.m["distribution"]["test"])
        self.assertEqual(sum(cm[i][i] for i in range(5)),self.m["correct"])
        self.assertEqual(sum(map(sum,cm)),self.m["test_n"])
        self.assertAlmostEqual(self.m["accuracy"],self.m["correct"]/self.m["test_n"])
        j = max(range(5),key=lambda i:self.m["distribution"]["train"][i])
        self.assertEqual(self.m["baseline_label"],L.LABELS[j])
        self.assertEqual(self.m["baseline_accuracy"],self.m["distribution"]["test"][j]/len(self.test))

    def test_three_exports_sorted(self):
        for filename,ncols in [("branches_full.csv",18),("indicators.csv",5),("ranking.csv",2)]:
            with (L.HOME/"results"/filename).open(encoding="utf-8-sig",newline="") as fh:
                reader=csv.reader(fh,delimiter=";")
                self.assertEqual(len(next(reader)),ncols)
                ids=[row[0] for row in reader]
            self.assertEqual(ids,[b.name for b in self.ranked])
        self.assertEqual(self.ranked[0].name,self.m["best"]["name"])
        self.assertEqual(self.ranked[-1].name,self.m["worst"]["name"])


if __name__=="__main__":
    unittest.main()
