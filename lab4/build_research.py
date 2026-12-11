"""Lab 4: provenance of analysis attempts, tested on synthetic examples."""
from build_protocol import (
    Graph, Literal, N, OWL, RDF, RDFS, ROOT, VERSION, XSD,
    PREFIX, QUERIES as PROTOCOL_QUERIES, build as build_protocol, csv_out,
    decimal, entity, exactly, execute, individual, prop, ru,
)
from rdflib import BNode, URIRef
from rdflib.compare import isomorphic

ONTOLOGY = URIRef("https://example.org/mer-lab4-music-research")
OUTPUT = ROOT / "music-arousal-research.owl"

QUERIES = {
    "Q9": """SELECT (STRAFTER(STR(?run), "#") AS ?attempt)
       ?reason ?human ?predicted ?gap WHERE {
 :DemoListener a :ListenerAnnotation; :observes ?reference; :dimension ?d;
   :onScale ?scale; :underProtocol ?protocol; :score ?human .
 ?reference :partOf ?track; :inAudioVersion ?wantedVersion;
   :startSec ?wantedStart; :endSec ?wantedEnd .
 ?protocol :assesses ?d .
 ?scale :scaleMin ?lo; :scaleMax ?hi .
 ?run a :AnalysisRun; :analyzesTrack ?track; :runStatus ?status .
 OPTIONAL { ?run :usesMetadata ?metadata . }
 OPTIONAL {
   ?run :usesExcerpt ?e .
   OPTIONAL { ?e :inAudioVersion ?version; :startSec ?start; :endSec ?end . }
 }
 OPTIONAL {
   ?num a :RecordedPrediction; :producedBy ?run;
     :observes ?observed; :dimension ?md; :onScale ?ms;
     :underProtocol ?mp; :score ?value .
 }
 BIND (IF(?status != :StatusSuccess, "запуск не завершился успешно",
       IF(BOUND(?metadata), "вход: метаданные",
       IF(!BOUND(?version), "аудиовход не зафиксирован",
       IF(?version != ?wantedVersion, "другая версия записи",
       IF(?start != ?wantedStart || ?end != ?wantedEnd, "другой интервал",
       IF(!BOUND(?value), "нет числового прогноза",
       IF(?observed != ?e, "прогноз не привязан к входному фрагменту",
       IF(?md != ?d || ?ms != ?scale || ?mp != ?protocol,
          "другая величина, шкала или протокол",
       IF(?value < ?lo || ?value > ?hi || ?human < ?lo || ?human > ?hi,
          "оценка вне шкалы", "сопоставимо"))))))))) AS ?reason)
 BIND (IF(?reason = "сопоставимо", ?value, ?notApplicable) AS ?predicted)
 BIND (ABS(?human - ?predicted) AS ?gap)
}
ORDER BY ?attempt
""",
    "Q10": """SELECT (STRAFTER(STR(?run), "#") AS ?attempt)
       (STRAFTER(STR(?status), "#") AS ?statusId)
       (STRAFTER(STR(?field), "#") AS ?fieldId) ?value WHERE {
 ?run a :AnalysisRun; :runStatus ?status; :analyzesTrack :ResearchDemoTrack .
 OPTIONAL {
   ?result a :CategoryResult; :producedBy ?run; :resultField ?field;
           :categoryValue ?value .
 }
}
ORDER BY ?attempt ?fieldId
""",
}


def build():
    g = build_protocol()
    g.remove((VERSION, None, None))
    entity(g, ONTOLOGY, OWL.Ontology, "Музыкальная активация: происхождение результатов")
    g.add((ONTOLOGY, OWL.versionInfo, Literal("3.0")))
    g.add((ONTOLOGY, RDFS.comment, ru(
        "Структура попыток приближена к music_research. Все примеры новых записей учебные."
    )))
    classes = {
        N.AnalysisRun: "Попытка анализа", N.AudioVersion: "Версия записи",
        N.VersionedExcerpt: "Фрагмент с известной версией записи",
        N.MetadataSnapshot: "Снимок входных метаданных", N.RunStatus: "Статус попытки",
        N.RecordedPrediction: "Числовой прогноз с указанием попытки",
        N.CategoryResult: "Категориальный результат", N.ResultField: "Поле результата",
    }
    for cls, label in classes.items():
        entity(g, cls, OWL.Class, label)
    g.add((N.VersionedExcerpt, RDFS.subClassOf, N.Excerpt))
    g.add((N.RecordedPrediction, RDFS.subClassOf, N.ModelPrediction))
    g.add((N.CategoryResult, OWL.disjointWith, N.Observation))
    g.add((N.VersionedExcerpt, OWL.disjointWith, N.MetadataSnapshot))
    for k, label in [(N.startSec, "начало, с"), (N.endSec, "конец, с")]:
        g.set((k, RDFS.range, XSD.decimal))
        g.add((k, RDFS.label, ru(label)))
        for s, value in list(g.subject_objects(k)):
            g.set((s, k, decimal(str(value))))

    for k, domain, range_, label, required in [
        (N.analyzesTrack, N.AnalysisRun, N.Track, "анализируемый трек", True),
        (N.executedModel, N.AnalysisRun, N.Model, "запущенная модель", True),
        (N.runStatus, N.AnalysisRun, N.RunStatus, "статус попытки", True),
        (N.usesExcerpt, N.AnalysisRun, N.VersionedExcerpt, "входной аудиофрагмент", False),
        (N.usesMetadata, N.AnalysisRun, N.MetadataSnapshot, "входные метаданные", False),
        (N.inAudioVersion, N.VersionedExcerpt, N.AudioVersion, "версия записи фрагмента", True),
        (N.versionOfTrack, N.AudioVersion, N.Track, "трек аудиоверсии", True),
        (N.metadataOfTrack, N.MetadataSnapshot, N.Track, "трек метаданных", True),
        (N.resultField, N.CategoryResult, N.ResultField, "вид результата", True),
    ]:
        prop(g, k, OWL.ObjectProperty, domain, range_, label)
        if required:
            exactly(g, domain, k, range_)
    # At most one explicit input; legacy attempts may have no recorded input.
    entity(g, N.recordedInput, OWL.ObjectProperty, "зафиксированный вход")
    for rel in (N.usesExcerpt, N.usesMetadata):
        g.add((rel, RDFS.subPropertyOf, N.recordedInput))
    cap = BNode()
    g.add((N.AnalysisRun, RDFS.subClassOf, cap))
    g.add((cap, RDF.type, OWL.Restriction))
    g.add((cap, OWL.onProperty, N.recordedInput))
    g.add((cap, OWL.maxCardinality, Literal(1, datatype=XSD.nonNegativeInteger)))
    # No domain here: two disjoint result classes share the same link.
    entity(g, N.producedBy, OWL.ObjectProperty, "получен в попытке")
    g.add((N.producedBy, RDFS.range, N.AnalysisRun))
    for cls in (N.RecordedPrediction, N.CategoryResult):
        exactly(g, cls, N.producedBy, N.AnalysisRun)
    for k, domain, kind, label, required in [
        (N.modelVersion, N.AnalysisRun, XSD.string, "версия модели в попытке", False),
        (N.runSettings, N.AnalysisRun, XSD.string, "параметры запуска", False),
        (N.attemptNumber, N.AnalysisRun, XSD.positiveInteger, "номер попытки", True),
        (N.failureReason, N.AnalysisRun, XSD.string, "причина сбоя", False),
        (N.metadataContent, N.MetadataSnapshot, XSD.string, "сохранённые метаданные", True),
        (N.categoryValue, N.CategoryResult, XSD.string, "категориальное значение", True),
    ]:
        prop(g, k, OWL.DatatypeProperty, domain, kind, label)
        if required:
            exactly(g, domain, k, kind, numeric=True)
    for k in (N.startSec, N.endSec):
        exactly(g, N.VersionedExcerpt, k, XSD.decimal, numeric=True)

    def inst(ref, cls, label, *pairs):
        individual(g, ref, cls, label, pairs)

    for ref, label in [
        (N.StatusSuccess, "Успешно"), (N.StatusError, "Ошибка"),
        (N.StatusInsufficient, "Недостаточно данных"),
    ]:
        inst(ref, N.RunStatus, label)
    for ref, label in [(N.GenreField,"Жанр"),(N.MoodField,"Настроение"),
                       (N.VocalField,"Вокал"),(N.ActivityField,"Категория активности")]:
        inst(ref, N.ResultField, label)
    track = N.ResearchDemoTrack
    inst(track, N.Track, "Учебный трек: две версии записи")
    for record, label, snippet, start in [
        (N.AudioV1, "Запись: версия 1", N.SliceV1, "30.0"),
        (N.AudioV2, "Запись: версия 2", N.SliceV2, "30.0"),
        (N.AudioV1, "Запись: версия 1", N.SliceShift, "30.25"),
    ]:
        inst(record, N.AudioVersion, label, (N.versionOfTrack, track))
        inst(snippet, N.VersionedExcerpt, f"Отрывок {start}–40 с, {label.lower()}",
             (RDF.type, N.Excerpt), (N.partOf, track), (N.inAudioVersion, record),
             (N.startSec, decimal(start)), (N.endSec, decimal("40.0")))
    g.add((N.AudioV1, OWL.differentFrom, N.AudioV2))
    inst(N.DemoMetadata, N.MetadataSnapshot, "Снимок текстовых метаданных",
         (N.metadataOfTrack, track), (N.metadataContent, Literal("title=Учебный трек; year=2026")))
    for model, label in [(N.NumericDemoModel, "Учебная модель активации"),
                         (N.TextDemoModel, "Учебная текстовая модель жанра"),
                         (N.CategoryDemoModel, "Учебная модель категории активности")]:
        inst(model, N.Model, label)
    inst(N.DemoListener, N.ListenerAnnotation, "Учебная оценка слушателя",
         (N.observes,N.SliceV1), (N.dimension,N.Arousal), (N.onScale,N.Scale01),
         (N.underProtocol,N.IsolatedProtocol), (N.score,decimal("0.70")))

    runs = [
        ("Match", "Тот же фрагмент", N.NumericDemoModel, N.SliceV1, None, "0.64", N.StatusSuccess),
        ("NewVersion", "Другая запись", N.NumericDemoModel, N.SliceV2, None, "0.69", N.StatusSuccess),
        ("Shift", "Интервал сдвинут на 0,25 с", N.NumericDemoModel, N.SliceShift, None, "0.71", N.StatusSuccess),
        ("Text", "Только метаданные", N.TextDemoModel, None, N.DemoMetadata, None, N.StatusSuccess),
        ("Category", "Только категория активности", N.CategoryDemoModel, N.SliceV1, None, None, N.StatusSuccess),
        ("Unknown", "Старый запуск без точного входа", N.NumericDemoModel, None, None, None, N.StatusSuccess),
        ("Failed", "Сбой аудиоанализа", N.NumericDemoModel, N.SliceV1, None, None, N.StatusError),
        ("Insufficient", "Метаданных недостаточно", N.TextDemoModel, None, None, None, N.StatusInsufficient),
    ]
    for num, (code, label, model, excerpt, metadata, score, status) in enumerate(runs, 1):
        run = N["Run" + code]
        pairs = [(N.analyzesTrack, track), (N.executedModel, model), (N.runStatus, status),
                 (N.attemptNumber, Literal(num, datatype=XSD.positiveInteger))]
        if code != "Unknown":
            pairs += [(N.modelVersion, Literal("demo-1")),
                      (N.runSettings, Literal("profile=demo"))]
        if excerpt:
            pairs.append((N.usesExcerpt, excerpt))
        if metadata:
            pairs.append((N.usesMetadata, metadata))
        if status != N.StatusSuccess:
            pairs.append((N.failureReason, Literal(label)))
        inst(run, N.AnalysisRun, label, *pairs)
        if score is not None:
            inst(N["Forecast" + code], N.RecordedPrediction, "Прогноз: " + label.lower(),
                 (RDF.type,N.ModelPrediction), (N.producedBy,run), (N.estimatedBy,model),
                 (N.observes,excerpt), (N.dimension,N.Arousal), (N.onScale,N.Scale01),
                 (N.underProtocol,N.IsolatedProtocol), (N.score,decimal(score)))
    for ref, run, field, value in [
        (N.TextGenre, N.RunText, N.GenreField, "рок"),
        (N.AudioActivity, N.RunCategory, N.ActivityField, "активное звучание"),
    ]:
        inst(ref, N.CategoryResult, value, (N.producedBy,run),
             (N.resultField,field), (N.categoryValue,Literal(value)))
    return g


def check(g):
    answers = {k: execute(g, PREFIX+q) for k,q in QUERIES.items()}
    overview = answers["Q9"][1]
    assert len(overview) == 8
    assert {row[0]:row[1] for row in overview} == {
        "RunCategory":"нет числового прогноза",
        "RunFailed":"запуск не завершился успешно",
        "RunInsufficient":"запуск не завершился успешно",
        "RunMatch":"сопоставимо", "RunNewVersion":"другая версия записи",
        "RunShift":"другой интервал", "RunText":"вход: метаданные",
        "RunUnknown":"аудиовход не зафиксирован",
    }
    assert [(row[3],row[4]) for row in overview if row[4] != "None"] == [("0.64","0.06")]
    categorical = answers["Q10"][1]
    assert len(categorical) == 8
    assert [(a,f,v) for a,_,f,v in categorical if f != "None"] == [
        ("RunCategory","ActivityField","активное звучание"), ("RunText","GenreField","рок"),
    ]
    assert {a:s for a,s,_,_ in categorical}["RunFailed"] == "StatusError"
    assert {a:s for a,s,_,_ in categorical}["RunInsufficient"] == "StatusInsufficient"
    assert execute(g, PREFIX+PROTOCOL_QUERIES["Q8"])[1] == []
    # Challenge the positive row; each independent change must suppress its number.
    for field, altered, expected in [
        (N.observes,N.SliceV2,"прогноз не привязан к входному фрагменту"),
        (N.underProtocol,N.ContextProtocol,"другая величина, шкала или протокол"),
        (N.onScale,N.Scale010,"другая величина, шкала или протокол"),
        (N.score,decimal("1.2"),"оценка вне шкалы"),
    ]:
        negative = Graph()
        negative += g
        negative.set((N.ForecastMatch, field, altered))
        altered_row = next(row for row in execute(negative,PREFIX+QUERIES["Q9"])[1]
                           if row[0] == "RunMatch")
        assert altered_row[1] == expected and altered_row[-2:] == ("None","None")
    return {k: (fields, [tuple("" if v == "None" else v for v in row) for row in rows])
            for k,(fields,rows) in answers.items()}


def main():
    g = build()
    check(g)
    payload = g.serialize(format="pretty-xml", encoding="utf-8")
    parsed = Graph().parse(data=payload, format="xml")
    assert isomorphic(g, parsed)
    answers = check(parsed)
    OUTPUT.write_bytes(payload)
    query_folder = ROOT / "queries" / "research"
    result_folder = ROOT / "results" / "research"
    for folder in (query_folder,result_folder):
        folder.mkdir(parents=True,exist_ok=True)
    for k, result in answers.items():
        (query_folder / f"{k}.rq").write_text(PREFIX+QUERIES[k], encoding="utf-8")
        csv_out(result_folder,k,result)
        print(k,result[1])
    print("OWL classes:", len(set(g.subjects(RDF.type,OWL.Class))),
          "individuals:",len(set(g.subjects(RDF.type,OWL.NamedIndividual))),"triples:",len(g))


if __name__ == "__main__":
    main()

