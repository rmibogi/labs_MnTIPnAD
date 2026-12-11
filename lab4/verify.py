from pathlib import Path
import csv, sys
from collections import Counter
from decimal import Decimal

root = Path(__file__).resolve().parent
local = root / ".verification-deps"
if local.is_dir():
    sys.path.insert(0, str(local))
from rdflib import Graph, Namespace
from rdflib.namespace import RDF, OWL

g = Graph().parse(root / "music-arousal.owl", format="xml")
n = Namespace("https://example.org/mer-lab4#")
assert len(set(g.subjects(RDF.type, OWL.Class))) == 12
assert len(set(g.subjects(RDF.type, OWL.ObjectProperty))) == 14
assert len(set(g.subjects(RDF.type, OWL.DatatypeProperty))) == 6
assert len(set(g.subjects(RDF.type, OWL.NamedIndividual))) == 29
assert len(set(g.subjects(RDF.type, OWL.Restriction))) == 10

def one(s, p):
    vals = list(g.objects(s, p))
    assert len(vals) == 1, (s,p,vals)
    return vals[0]

for ex in g.subjects(RDF.type, n.Excerpt):
    assert 0 <= int(one(ex,n.startSec)) < int(one(ex,n.endSec))
    assert (one(ex,n.partOf), RDF.type, n.Track) in g
for cls in (n.ListenerAnnotation,n.ModelPrediction):
    for record in g.subjects(RDF.type, cls):
        assert one(record,n.dimension) == n.Arousal
        assert 0 <= Decimal(one(record,n.score)) <= 1
        assert (one(record,n.observes), RDF.type, n.Excerpt) in g
        assert one(record,n.synthetic).toPython() is True
for pair in g.subjects(RDF.type,n.PairComparison):
    assert one(pair,n.excerptA) != one(pair,n.excerptB)
    assert one(pair,n.verdict) in (n.VerdictA,n.VerdictB,n.VerdictTie)
    assert one(pair,n.compares) == n.Energy
for m in g.subjects(RDF.type,n.FeatureMeasurement):
    assert (one(m,n.measurementOf), RDF.type, n.Excerpt) in g
    assert (one(m,n.featureType), RDF.type, n.FeatureType) in g
    assert one(m,n.synthetic).toPython() is True

out = root / "results"
out.mkdir(exist_ok=True)
for path in sorted((root/"queries").glob("Q*.rq")):
    ans = g.query(path.read_text(encoding="utf-8"))
    rows = [tuple(str(x) for x in row) for row in ans]
    if path.stem == "Q1":
        assert set((r[1],r[2]) for r in rows) == {("Среднеквадратичный уровень сигнала","dBFS"),("Спектральный поток","безразмерный"),("Частота атак","событий/с")}
    elif path.stem == "Q2":
        assert [Decimal(r[-1]) for r in rows] == [Decimal(".05"),Decimal(".06")]
    elif path.stem == "Q3":
        assert [(r[0],r[-1]) for r in rows] == [("PairAB","B"),("PairBA","A"),("PairTie","ничья")]
    elif path.stem == "Q4":
        assert len(rows) == 1 and rows[0][0] == "DEAM" and rows[0][1] != rows[0][2]
    else:
        raise AssertionError(path)
    with (out/(path.stem+".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w=csv.writer(f)
        w.writerow(map(str,ans.vars)); w.writerows(rows)
    print(path.stem, len(rows), rows)
print("PASS: RDF/XML and SPARQL checked.", len(g), "triples.")
