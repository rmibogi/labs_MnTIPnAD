
"""Build and verify the protocol-aware OWL 2 teaching version of Lab 4."""
import csv
from decimal import Decimal
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".verification-deps"
if LOCAL.is_dir():
    sys.path.insert(0, str(LOCAL))

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

BASE = URIRef("https://example.org/mer-lab4")
VERSION = URIRef("https://example.org/mer-lab4-protocol")
N = Namespace(str(BASE) + "#")

PREFIX = """
PREFIX : <https://example.org/mer-lab4#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
""".lstrip()

QUERIES = {
    "Q5": """SELECT ?excerpt ?human ?predicted (ABS(?human - ?predicted) AS ?gap) WHERE {
 ?h a :ListenerAnnotation; :observes ?e; :dimension ?d; :onScale ?s;
    :underProtocol ?p; :score ?human .
 ?m a :ModelPrediction; :observes ?e; :dimension ?d; :onScale ?s;
    :underProtocol ?p; :score ?predicted .
 ?p :assesses ?d .
 ?s :scaleMin ?lo; :scaleMax ?hi .
 ?e rdfs:label ?excerpt .
 FILTER (?human >= ?lo && ?human <= ?hi && ?predicted >= ?lo && ?predicted <= ?hi)
}
ORDER BY ?excerpt
""",
    "Q6": """SELECT (STRAFTER(STR(?h), "#") AS ?rating)
       (STRAFTER(STR(?m), "#") AS ?prediction) ?sameScale ?sameProtocol WHERE {
 ?h a :ListenerAnnotation; :observes ?e; :dimension ?d;
    :onScale ?hs; :underProtocol ?hp .
 ?m a :ModelPrediction; :observes ?e; :dimension ?d;
    :onScale ?ms; :underProtocol ?mp .
 BIND (?hs = ?ms AS ?sameScale)
 BIND (?hp = ?mp AS ?sameProtocol)
 FILTER (!?sameScale || !?sameProtocol)
}
ORDER BY ?rating
""",
    "Q7": """SELECT (STRAFTER(STR(?record), "#") AS ?recordId)
       (STRAFTER(STR(?a), "#") AS ?first) (STRAFTER(STR(?b), "#") AS ?second)
       ?winner WHERE {
 ?record a :PairComparison; :pairProtocol :WholePairProtocol; :excerptA ?a;
         :excerptB ?b; :verdict ?v; :compares :Energy .
 ?a :partOf ?track . ?b :partOf ?track .
 FILTER (?a != ?b && ?v IN (:VerdictA,:VerdictB,:VerdictTie))
 BIND (IF(?v = :VerdictTie, "ничья",
       STRAFTER(STR(IF(?v = :VerdictA, ?a, ?b)), "#")) AS ?winner)
}
ORDER BY ?recordId
""",
    "Q8": """SELECT DISTINCT (STRAFTER(STR(?item), "#") AS ?record) ?problem WHERE {
 { ?item a :Excerpt; :startSec ?start; :endSec ?end .
   FILTER (?start >= ?end)
   BIND ("неверный интервал" AS ?problem) }
 UNION
 { VALUES ?type { :ListenerAnnotation :ModelPrediction }
   ?item a ?type .
   FILTER NOT EXISTS { ?item :score ?score }
   BIND ("нет оценки" AS ?problem) }
 UNION
 { VALUES ?type { :ListenerAnnotation :ModelPrediction }
   ?item a ?type; :onScale ?scale; :score ?value .
   ?scale :scaleMin ?lo; :scaleMax ?hi .
   FILTER (?value < ?lo || ?value > ?hi)
   BIND ("оценка вне шкалы" AS ?problem) }
 UNION
 { ?item a :PairComparison; :excerptA ?part; :excerptB ?part .
   BIND ("фрагмент сравнивается сам с собой" AS ?problem) }
}
ORDER BY ?record ?problem
""",
}


def ru(name):
    return Literal(name, lang="ru")


def decimal(value):
    return Literal(Decimal(value), datatype=XSD.decimal)


def entity(g, ref, cls, label):
    g.add((ref, RDF.type, cls))
    g.add((ref, RDFS.label, ru(label)))


def individual(g, ref, cls, label, pairs=()):
    entity(g, ref, OWL.NamedIndividual, label)
    g.add((ref, RDF.type, cls))
    g.add((ref, N.synthetic, Literal(True)))
    for prop, value in pairs:
        g.add((ref, prop, value))


def prop(g, ref, kind, from_cls, to_cls, label):
    entity(g, ref, kind, label)
    g.add((ref, RDFS.domain, from_cls))
    g.add((ref, RDFS.range, to_cls))


def exactly(g, cls, property_, value_type, numeric=False):
    r = BNode()
    g.add((cls, RDFS.subClassOf, r))
    g.add((r, RDF.type, OWL.Restriction))
    g.add((r, OWL.onProperty, property_))
    g.add((r, OWL.qualifiedCardinality, Literal(1, datatype=XSD.nonNegativeInteger)))
    g.add((r, OWL.onDataRange if numeric else OWL.onClass, value_type))


def build():
    g = Graph().parse(ROOT / "music-arousal.owl", format="xml")
    g.bind("mer", N)
    g.remove((BASE, None, None))
    entity(g, VERSION, OWL.Ontology, "Музыкальная активация: шкалы и протоколы сравнения")
    g.add((VERSION, OWL.versionInfo, Literal("2.0")))
    g.add((VERSION, RDFS.comment, ru("Синтетические примеры. Данные DEAM не импортированы; модель не обучалась.")))
    for cls, name in [(N.Scale, "Числовая шкала"), (N.ListeningProtocol, "Протокол оценивания"),
                      (N.NumericProtocol, "Числовой протокол"), (N.PairProtocol, "Парный протокол")]:
        entity(g, cls, OWL.Class, name)
    for cls in (N.NumericProtocol, N.PairProtocol):
        g.add((cls, RDFS.subClassOf, N.ListeningProtocol))
    g.add((N.NumericProtocol, OWL.disjointWith, N.PairProtocol))
    for c, k, a, b, name in [
        (N.onScale, OWL.ObjectProperty, N.Observation, N.Scale, "использует шкалу"),
        (N.underProtocol, OWL.ObjectProperty, N.Observation, N.NumericProtocol, "относится к протоколу"),
        (N.assesses, OWL.ObjectProperty, N.ListeningProtocol, N.Dimension, "оценивает величину"),
        (N.pairProtocol, OWL.ObjectProperty, N.PairComparison, N.PairProtocol, "протокол парного сравнения"),
        (N.scaleMin, OWL.DatatypeProperty, N.Scale, XSD.decimal, "нижняя граница шкалы"),
        (N.scaleMax, OWL.DatatypeProperty, N.Scale, XSD.decimal, "верхняя граница шкалы"),
    ]:
        prop(g, c, k, a, b, name)
        exactly(g, a, c, b, numeric=k == OWL.DatatypeProperty)
    exactly(g, N.Observation, N.score, XSD.decimal, numeric=True)
    for item, name, maximum in [(N.Scale01, "Шкала 0–1", "1"), (N.Scale010, "Шкала 0–10", "10")]:
        individual(g, item, N.Scale, name, [(N.scaleMin, decimal("0")), (N.scaleMax, decimal(maximum))])
    for item, cls, name, dim in [
        (N.IsolatedProtocol, N.NumericProtocol, "Числовая оценка отдельного фрагмента", N.Arousal),
        (N.ContextProtocol, N.NumericProtocol, "Оценка фрагмента в контексте всего трека", N.Arousal),
        (N.WholePairProtocol, N.PairProtocol, "Два фрагмента: A, B или ничья", N.Energy),
    ]:
        individual(g, item, cls, name, [(N.assesses, dim)])
    for item in (N.HumanA, N.HumanB, N.PredA, N.PredB):
        g.add((item, N.onScale, N.Scale01))
        g.add((item, N.underProtocol, N.IsolatedProtocol))
    for item, name, value, scale, protocol in [
        (N.HumanA10, "Оценка A по шкале 0–10", "3", N.Scale010, N.IsolatedProtocol),
        (N.HumanAContext, "Оценка A после прослушивания трека", "0.55", N.Scale01, N.ContextProtocol),
    ]:
        individual(g, item, N.ListenerAnnotation, name, [
            (N.observes,N.ExcerptA), (N.dimension,N.Arousal), (N.score,decimal(value)),
            (N.onScale,scale), (N.underProtocol,protocol),
        ])
    for item in (N.PairAB, N.PairBA, N.PairTie, N.PairCross):
        g.add((item, N.pairProtocol, N.WholePairProtocol))
    return g


def defective_copy(g):
    bad = Graph()
    bad += g
    for new, old, cls, changes in [
        (N.BadInterval, N.ExcerptA, N.Excerpt, {N.startSec: Literal(12,datatype=XSD.nonNegativeInteger)}),
        (N.NoScore, N.HumanA, N.ListenerAnnotation, {N.score: None}),
        (N.OutOfScale, N.HumanA, N.ListenerAnnotation, {N.score: decimal("1.4")}),
        (N.SameExcerpt, N.PairAB, N.PairComparison, {N.excerptB: N.ExcerptA}),
    ]:
        for predicate, value in g.predicate_objects(old):
            if predicate not in changes and predicate != RDFS.label:
                bad.add((new,predicate,value))
        for predicate, value in changes.items():
            if value is not None:
                bad.add((new,predicate,value))
    return bad


def execute(g, query):
    ans = g.query(query)
    return list(map(str, ans.vars)), [tuple(map(str, row)) for row in ans]


def csv_out(folder, name, result):
    fields, rows = result
    with (folder / f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def main():
    owl = ROOT / "music-arousal-protocol.owl"
    build().serialize(destination=owl, format="pretty-xml", encoding="utf-8")
    g = Graph().parse(owl,format="xml")
    query_out = ROOT / "queries" / "protocol"
    result_out = ROOT / "results" / "protocol"
    for folder in (query_out,result_out):
        folder.mkdir(parents=True,exist_ok=True)
    results = {}
    for key, query in QUERIES.items():
        path=query_out / f"{key}.rq"
        path.write_text(PREFIX+query,encoding="utf-8")
        results[key]=execute(g,path.read_text(encoding="utf-8"))
        csv_out(result_out,key,results[key])
        print(key,results[key][1])
    assert [Decimal(r[-1]) for r in results["Q5"][1]] == [Decimal(".05"),Decimal(".06")]
    assert results["Q6"][1] == [
        ("HumanA10","PredA","false","true"),("HumanAContext","PredA","true","false")]
    assert [(r[0],r[-1]) for r in results["Q7"][1]] == [
        ("PairAB","ExcerptB"),("PairBA","ExcerptB"),("PairTie","ничья")]
    assert results["Q8"][1] == []
    bad = execute(defective_copy(g),PREFIX+QUERIES["Q8"])
    assert bad[1] == [
        ("BadInterval","неверный интервал"),("NoScore","нет оценки"),
        ("OutOfScale","оценка вне шкалы"),("SameExcerpt","фрагмент сравнивается сам с собой")]
    csv_out(result_out,"Q8_negative_controls",bad)
    print("Q8 negative controls:",bad[1])
    print("OWL classes:",len(set(g.subjects(RDF.type,OWL.Class))),
          "individuals:",len(set(g.subjects(RDF.type,OWL.NamedIndividual))),"triples:",len(g))


if __name__ == "__main__":
    main()

