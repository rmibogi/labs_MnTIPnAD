"""Отчёт к лабораторной работе 3. Данные берутся из results/metrics.json и CSV.

Запуск: python make_report.py [--pdf] [--out КАТАЛОГ].
Требуются python-docx и Pillow. Флаг --pdf использует установленный Word для Windows.
"""
from argparse import ArgumentParser
import csv
import io
import json
from math import ceil
from statistics import median
import os
from pathlib import Path
import shutil
import subprocess
import sys
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent
RESULTS = BASE / 'results'
STEM = 'МиТИОиАД - Лабораторная 3 - Ракк Р А'
DARK, TEAL, DIM = '163746', '06736A', '4C626C'
BG, ALT, GRID = 'E8F2F0', 'F3F6F7', 'C9D5D9'
MONTHS = ['янв', 'фев', 'мар', 'апр', 'май', 'июн', 'июл', 'авг', 'сен', 'окт', 'ноя', 'дек']
BOUNDS = ['R < 0', '0 ≤ R < 30', '30 ≤ R < 50', '50 ≤ R ≤ 100', 'R > 100']

def num(x, digits=2):
    return f'{float(x):.{digits}f}'.replace('.', ',').replace('-', '−')

def pct(x, digits=1):
    return num(100 * float(x), digits) + ' %'

def rgb(v):
    return RGBColor.from_string(v)

def runfont(run, family='Times New Roman', size=13, bold=False, color='1E2426', italic=False):
    run.font.name = family
    run._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'), family)
    run.font.size = Pt(size); run.font.bold = bold; run.font.color.rgb = rgb(color); run.italic = italic
    return run

def para(doc, text='', size=13, before=0, after=6, bold=False, color='1E2426', align=None, family='Times New Roman', line=1.24, italic=False, keep=False):
    p=doc.add_paragraph()
    f=p.paragraph_format; f.space_before=Pt(before); f.space_after=Pt(after); f.line_spacing=line; f.keep_together=True; f.keep_with_next=keep
    if align is not None: p.alignment=align
    runfont(p.add_run(str(text)),family,size,bold,color,italic)
    return p

def heading(d, num_, text):
    p=d.add_paragraph(style='Heading 1')
    p.paragraph_format.space_before=Pt(0); p.paragraph_format.space_after=Pt(12); p.paragraph_format.line_spacing=1.03
    runfont(p.add_run(f'{num_}. {text}'), 'Arial', 20, True, DARK)
    return p

def sub(d,t):
    return para(d,t,12,before=5,after=4,bold=True,color=TEAL,family='Arial',line=1.05,keep=True)

def cap(d,t):
    return para(d,t,10.5,before=4,after=8,color=DIM,line=1.09)

def fill(cell, value):
    tcPr=cell._tc.get_or_add_tcPr()
    sh=OxmlElement('w:shd');sh.set(qn('w:fill'), value);tcPr.append(sh)

def border_table(tab):
    pr=tab._tbl.tblPr
    b=OxmlElement('w:tblBorders')
    for side in ['top','left','bottom','right','insideH','insideV']:
        e=OxmlElement('w:'+side);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),GRID);b.append(e)
    pr.append(b)
    mar=OxmlElement('w:tblCellMar')
    for k,v in [('top',48),('bottom',48),('start',75),('end',75)]:
        el=OxmlElement('w:'+k);el.set(qn('w:w'),str(v));el.set(qn('w:type'),'dxa');mar.append(el)
    pr.append(mar)

def table(d, headers, entries, widths, *, size=11, shades=None, center=True):
    t=d.add_table(rows=1+len(entries),cols=len(headers)); t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    border_table(t)
    for c,w in zip(t.columns,widths): c.width=Cm(w)
    for i, row in enumerate([headers]+list(entries)):
        trpr=t.rows[i]._tr.get_or_add_trPr();trpr.append(OxmlElement('w:cantSplit'))
        if i==0: trpr.append(OxmlElement('w:tblHeader'))
        for j,val in enumerate(row):
            c=t.cell(i,j);c.width=Cm(widths[j]);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            bg=DARK if i==0 else (shades(i-1,j) if shades else None) or (ALT if i%2==0 else 'FFFFFF')
            fill(c,bg)
            p=c.paragraphs[0];p.paragraph_format.space_after=Pt(0);p.paragraph_format.space_before=Pt(0);p.paragraph_format.line_spacing=1.02
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER if (i==0 or (center and j>0)) else WD_ALIGN_PARAGRAPH.LEFT
            runfont(p.add_run(str(val)),'Arial',size,i==0,'FFFFFF' if i==0 else DARK)
    return t

def fontsize(weights,px):
    for f in ([Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/('arialbd.ttf' if weights else 'arial.ttf'),
               Path('/usr/share/fonts/truetype/dejavu')/('DejaVuSans-Bold.ttf' if weights else 'DejaVuSans.ttf')]):
        if f.is_file(): return ImageFont.truetype(str(f),px)
    try: return ImageFont.truetype('DejaVuSans.ttf',px)
    except OSError: return ImageFont.load_default()

def chart(d, a, b):
    """Рисуем два исходных годовых ряда; каждая точка — фактическая выручка."""
    W,H=1480,480; img=Image.new('RGB',(W,H),'white'); g=ImageDraw.Draw(img)
    x0,y0,x1,y1=105,101,1440,396
    vals=[a['monthly'],b['monthly']]
    vmin=min(float(q) for v in vals for q in v); vmax=max(float(q) for v in vals for q in v)
    mag=(vmax-vmin)/4 or 1
    step=next((k for k in (5,10,20,25,50,100,200,500,1000,2000,5000,10000) if k>=mag),10000)
    low=max(0, (int(vmin)//step)*step);high=max(low+step,ceil(vmax/step)*step)
    X=lambda j: round(x0+(x1-x0)*j/11)
    Y=lambda v: round(y1-(y1-y0)*(float(v)-low)/(high-low))
    f=fontsize(False,26); fb=fontsize(True,27); fs=fontsize(False,22)
    g.text((15,14),'Выручка, тыс. руб.',font=fb,fill='#163746')
    cl=['#08766F','#AD4D29']
    for j,(w,data) in enumerate(zip(('Максимальный R','Минимальный R'),(a,b))):
        xx=492+475*j;g.line((xx,33,xx+43,33),fill=cl[j],width=7);g.text((xx+55,17),f"{w}: {data['name']}",font=fs,fill='#163746')
    for v in range(low,high+1,step):
        y=Y(v);g.line((x0,y,x1,y),fill='#D9E2E4',width=2);g.text((x0-12,y),str(v),font=f,fill='#52656C',anchor='rm')
    for j,m in enumerate(MONTHS):g.text((X(j),y1+18),m,font=f,fill='#314952',anchor='mt')
    for s,vs in enumerate(vals):
        pts=[(X(i),Y(v)) for i,v in enumerate(vs)]; g.line(pts,fill=cl[s],width=7)
        for x,y in pts:g.ellipse((x-5,y-5,x+5,y+5),fill=cl[s])
    stream=io.BytesIO();img.save(stream,'PNG');stream.seek(0)
    d.add_picture(stream,width=Cm(16.15));d.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER;d.paragraphs[-1].paragraph_format.space_after=Pt(0)

def page(d):
    d.add_page_break()

def footer(sec):
    sec.different_first_page_header_footer=True
    p=sec.footer.paragraphs[0];p.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    runfont(p.add_run('МиТИОиАД   /   Лабораторная работа 3          '),'Arial',9,False,DIM)
    r=p.add_run(); fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');r._r.addnext(fld)

def front(d):
    center=WD_ALIGN_PARAGRAPH.CENTER
    para(d,'ОТЧЁТ',25,before=126,after=4,bold=True,color=DARK,align=center)
    para(d,'по исследовательской лабораторной работе № 3',15,after=26,align=center)
    para(d,'Классификация филиалов по месячной выручке',19,after=7,bold=True,color=DARK,align=center)
    para(d,'Метод k ближайших соседей',15,after=75,align=center)
    para(d,'Выполнил: Ракк Р. А.\\nГруппа: ИСТмд-11\\nПроверил: Шишкин В. В.'.replace('\\n','\n'),14,after=55,align=WD_ALIGN_PARAGRAPH.RIGHT)
    para(d,'2026',14,align=center)

def read_ranking():
    path=RESULTS/'ranking.csv'
    with path.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.reader(f,delimiter=';'))
    h,*r=rows
    def col(names):
        return next((i for i,v in enumerate(h) if v.strip().lower() in names),None)
    nc=col({'name','филиал','название','branch','branch_id','имя'});rc=col({'r','rating','рейтинг'})
    if nc is None or rc is None: raise ValueError('Неизвестные заголовки ranking.csv: '+str(h))
    return [(v[nc],float(v[rc].replace(',','.'))) for v in r]

def ages(row): return [str(int(float(x))) for x in row['monthly']]
def ranked(d,m):
    rows=read_ranking(); n=len(rows); order=list(range(min(3,n)))+list(range(max(3,n-3),n))
    output=[[str(i+1),rows[i][0],num(rows[i][1])] for i in order]
    output.insert(min(3,len(output)),['…','…','…'])
    table(d,['Место','Филиал','Рейтинг R'],output,[3.4,8.4,4.4],size=10.5)
    cap(d,'Таблица 2. Начало и конец сводки; полный список по убыванию приведён в ranking.csv.')

def count_votes(e):
    v=e.get('votes')
    if isinstance(v,dict): return [(str(k),int(a)) for k,a in v.items() if int(a)]
    counts={}
    for a in e['neighbors']: counts[a['label']]=counts.get(a['label'],0)+1
    return list(counts.items())

def make(m, dest):
    d=Document();sec=d.sections[0];sec.page_width=Cm(21);sec.page_height=Cm(29.7);sec.left_margin=Cm(2.8);sec.right_margin=Cm(1.8);sec.top_margin=Cm(2.1);sec.bottom_margin=Cm(2);sec.footer_distance=Cm(.9)
    prop=d.core_properties;prop.title='Классификация филиалов по месячной выручке';prop.subject='МиТИОиАД. Лабораторная работа № 3';prop.author='Ракк Р. А.';prop.comments=''
    footer(sec);front(d);page(d)
    heading(d,1,'Постановка и разметка данных')
    para(d,'Требуется определить группу нового филиала по двенадцати месячным выручкам. Сначала рассчитаем рейтинг для известных филиалов и присвоим им классы. Затем проверим, насколько точно класс можно предсказать по соседним годовым рядам, не передавая рейтинг классификатору.')
    n,tr,te=m['n'],m['train_n'],m['test_n']
    para(d,f'Исходная выборка содержит {n} синтетических филиалов. В каждой строке текстового файла записаны имя без пробелов и двенадцать целых сумм за январь–декабрь в тыс. руб. Название служит идентификатором и не участвует в расчёте расстояний. Генератор сочетает базовый уровень, линейное изменение, сезонную волну и случайный шум. После округления выручка не меньше 1 тыс. руб. Зерно генерации: {m["seed"]}.')
    sub(d,'Как рассчитан рейтинг')
    table(d,['Обозначение','Расчёт по ряду x₁, …, x₁₂'],[
        ['V   Средняя выручка','Сумма 12 месячных значений / 12'],
        ['S   Помесячное колебание','Сумма |xₘ − xₘ₋₁| за месяцы 2…12 / 11'],
        ['T   Накопленное изменение','Сумма (xₘ − xₘ₋₁) за месяцы 2…12 = x₁₂ − x₁'],
        ['R   Рейтинг','0,2 × V + 0,4 × S + 0,4 × T']
    ],[6.0,10.2],size=10.5,center=False)
    para(d,'В условии S и T описаны словами. Здесь S измеряет величину колебаний, а T сохраняет их знак. Поэтому при равных V и T более неровный ряд получит больший R: в заданной формуле перед S стоит плюс. Классы ниже условны и не являются управленческой оценкой реальных предприятий.',12, before=5)
    labels=m['labels'];di=m['distribution']
    sub(d,'Границы классов и представительство')
    table(d,['Класс','Интервал','Всего','Обучение','Тест'],[[c,BOUNDS[i],di['all'][i],di['train'][i],di['test'][i]] for i,c in enumerate(labels)], [4.6,4.0,2.5,2.6,2.5],size=10.5)
    cap(d,'Таблица 1. Метки определяются по неокруглённому R. Значение 100 входит в класс «хорошие».')
    page(d); heading(d,2,'Рейтинг и крайние случаи')
    a,b=m['best'],m['worst']
    para(d,f'Первое место занимает {a["name"]}: R = {num(a["R"])}. На последнем месте {b["name"]}: R = {num(b["R"])}. Для сравнения на рисунке оба филиала показаны в одинаковом масштабе.')
    chart(d,a,b); cap(d,'Рисунок 1. Две полные траектории выручки. Цвет линии отличает филиалы; единицы шкалы — тысячи рублей.')
    table(d,['Филиал','V','S','T','R','Класс'],[[h['name'],num(h['V']),num(h['S']),num(h['T']),num(h['R']),h['label']] for h in (a,b)], [3.5,2.0,2.0,2.15,2.2,4.35],size=10)
    para(d,f'У {a["name"]} разность декабря и января равна {int(a["monthly"][11])} − {int(a["monthly"][0])} = {num(a["T"],0)} тыс. руб.; она даёт {num(.4*a["T"])} пункта рейтинга. Поэтому одной средней выручки недостаточно для расстановки по местам.',12,before=5)
    ranked(d,m)
    page(d);heading(d,3,'Настройка k без тестовых ответов')
    para(d,f'Выборку разделили по классам: {tr} филиалов для обучения и {te} для итоговой проверки. Все двенадцать месяцев одного филиала остаются вместе. В тесте представлены все пять классов.')
    sub(d,'Расстояние и решение')
    para(d,'Для каждого нового ряда x считаем обычное евклидово расстояние до каждого обучающего ряда y по 12 исходным координатам. Каждый месяц имеет один и тот же вес и измеряется в одних единицах; стандартизация не применялась.')
    para(d,'d(x, y) = √[(x₁ − y₁)² + … + (x₁₂ − y₁₂)²]',16,before=2,after=8,bold=True,color=DARK,align=WD_ALIGN_PARAGRAPH.CENTER)
    para(d,'Выбираем k ближайших обучающих объектов. Каждый отдаёт один голос своему классу. При равенстве голосов побеждает ближайший сосед из участвующих в ничьей классов; равные расстояния упорядочиваются по имени. Показатели V, S, T, R и название не используются как дополнительные признаки.')
    sub(d,'Внутренняя проверка')
    para(d,'Разбиение на обучение и тест имеет зерно 73104; внутреннее разбиение — 73105. Обучающую часть разбили на пять стратифицированных блоков. Для каждого k один блок по очереди был проверочным, остальные четыре задавали соседей. Критерий выбора — доля правильных ответов по всем пяти блокам; при равенстве выбирается меньшее k.',12)
    vals=m['cv']; table(d,['k','Верно','Всего','Доля верных'],[[v['k'],v['correct'],v['n'],pct(v['accuracy'])] for v in vals],[2.4,4.4,4.4,5.0],size=10.5,shades=lambda i,j:BG if vals[i]['k']==m['k'] else None)
    cap(d,'Таблица 3. Выбор числа соседей на обучающей выборке. Сравнение на отложенном тесте не использовалось для настройки.')
    selected=next(v for v in vals if v['k']==m['k'])
    para(d,f'Выбрано k = {m["k"]}: {selected["correct"]} верных ответов из {selected["n"]} ({pct(selected["accuracy"])}). При итоговой проверке все {tr} обучающих филиалов снова доступны как соседи.',12)
    page(d);heading(d,4,'Качество на отложенном тесте')
    para(d,f'Для фиксированного k = {m["k"]} правильно классифицированы {m["correct"]} из {te} филиалов ({pct(m["accuracy"],2)}). Предсказание наиболее частого в обучении класса даёт на том же тесте {pct(m["baseline_accuracy"],2)}. Среднее F1 по пяти классам с одинаковым весом (macro-F1) — {num(m["macro_f1"],3)}.')
    sub(d,'Матрица ошибок')
    cm=m['confusion']; colnames=['ОТВ','ПЛ','СР','ХОР','ОТЛ']
    table(d,['Истинный класс']+colnames+['Всего'],[[name]+list(cm[i])+[sum(cm[i])] for i,name in enumerate(labels)], [4.5,1.9,1.9,1.9,1.9,1.9,2.2],size=10.5,shades=lambda i,j:('BCE1DB' if j==i+1 else ('FCEBD9' if 0<j<6 and cm[i][j-1]>0 else None)))
    cap(d,'Таблица 4. По строкам — истинный класс, по столбцам — прогноз. ОТВ, ПЛ, СР, ХОР, ОТЛ идут в том же порядке, что названия строк. Диагональ — верные ответы.')
    sub(d,'Результат для каждого класса')
    pc=m['per_class']
    table(d,['Класс','Precision','Recall','F1','Объектов'],[[v['label'],num(v['precision'],3),num(v['recall'],3),num(v['f1'],3),v['support']] for v in pc], [4.5,3.2,2.9,2.8,2.8],size=10.5)
    cap(d,'Таблица 5. Precision — доля верных среди прогнозов данного класса; recall — доля найденных среди реально принадлежащих классу. F1 — их гармоническое среднее.')
    err=te-m['correct']; maxbin=max((cm[i][j],i,j) for i in range(len(labels)) for j in range(len(labels)) if i!=j)
    if err:
        weak=min(pc,key=lambda v:v['recall']); wi=labels.index(weak['label']);para(d,f'Хуже всего распознан класс «{weak["label"]}»: верно {cm[wi][wi]} из {weak["support"]} строк. Низкая полнота этого класса не видна из одной общей доли верных ответов.',12)
        adj=sum(cm[i][j] for i in range(len(labels)) for j in range(len(labels)) if abs(i-j)==1)
        if maxbin[0]:
            s=f'Из {err} ошибок {adj} пришлись на соседние группы шкалы рейтинга. Одна из наиболее частых путаниц: истинный класс «{labels[maxbin[1]]}», прогноз «{labels[maxbin[2]]}» ({maxbin[0]}).'
            para(d,s,12)
    page(d);heading(d,5,'Прогноз для нового филиала')
    e=m['new_example'];nb=e['neighbors'];counts=count_votes(e)
    para(d,f'Филиал {e["name"]} не использовался при обучении или выборе k. Ниже его двенадцать сумм выручки и обучающие филиалы, которые участвуют в решении.')
    table(d,MONTHS,[ages(e)], [1.35]*12,size=9.5)
    cap(d,'Таблица 6. Значения с января по декабрь, тыс. руб.')
    sub(d,'Ближайшие обучающие филиалы')
    table(d,['№','Филиал','Класс соседа','Расстояние'], [[i+1,a['name'],a['label'],num(a['distance'])] for i,a in enumerate(nb)],[1.5,4.5,5.7,4.5],size=9.4 if len(nb)>9 else 10.5)
    cap(d,'Таблица 7. Расстояния по исходным 12-мерным рядам, от меньшего к большему.')
    votes='; '.join(f'{a}: {b}' for a,b in sorted(counts,key=lambda p:-p[1]))
    sub(d,'Голосование и независимая проверка')
    para(d,f'Голоса: {votes}. Прогноз k-NN: «{e["prediction"]}».',13)
    para(d,f'Для проверки после прогноза: V = {num(e["V"])}, S = {num(e["S"])}, T = {num(e["T"])}. По формуле R = {num(e["R"])}; интервал соответствует классу «{e["label"]}». При расчёте R использовались неокруглённые значения.',12)
    page(d);heading(d,6,'Что следует из эксперимента')
    y=m['test_example'];testvotes='; '.join(f'{a}: {b}' for a,b in sorted(count_votes(y),key=lambda p:-p[1]));same='совпал' if y['label']==y['prediction'] else 'не совпал'
    para(d,f'Пример для проверки голосования: {y["name"]}, R = {num(y["R"])}. По рейтингу это класс «{y["label"]}», прогноз соседей — «{y["prediction"]}». Ответ {same} с разметкой. Голоса: {testvotes}. Для иллюстрации выбрана первая по имени правильно распознанная тестовая строка с разногласием соседей, поэтому это не оценка качества по одному примеру. Эта строка уже входит в итоговую матрицу.')
    errrows=m.get('mistakes',[])[:4]
    if errrows:
        sub(d,'Примеры расхождений')
        table(d,['Филиал','R','По рейтингу','По соседям'],[[v['name'],num(v['R']),v['label'],v['prediction']] for v in errrows],[4.1,2.7,4.7,4.7],size=10.5)
        cap(d,'Таблица 8. Примеры ошибок отложенной выборки. Полный список прогнозов приведён в predictions.csv.')
    with (RESULTS/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:
        gaps = {True: [], False: []}
        for a in csv.DictReader(f,delimiter=';'):
            val=float(a['R'].replace(',','.')); gaps[a['Верно']=='1'].append(min(abs(val-t) for t in (0,30,50,100)))
    if gaps[True] and gaps[False]:
        para(d,f'Медианное расстояние рейтинга до ближайшей границы класса составило {num(median(gaps[False]))} пункта для ошибочных прогнозов и {num(median(gaps[True]))} для верных. В этом опыте типичная ошибка пришлась ближе к порогу, чем типичный правильный прогноз.',12)
    sub(d,'Вывод')
    para(d,f'В этих синтетических данных k-NN с k = {m["k"]} восстановил класс в {pct(m["accuracy"])} случаев. Близость двух годовых траекторий не гарантирует одинаковой группы: даже малое изменение R рядом с порогом может изменить метку. Уровень выручки при выбранной метрике сохраняет влияние на расстояние.')
    para(d,'Если доступны все двенадцать значений и известна формула разметки, точное вычисление R и проверка интервала дают верный класс по построению. Классификатор здесь нужен для исследования метода; его результат не доказывает пригодность для других компаний или реальной оценки эффективности.')
    sub(d,'Как воспроизвести')
    para(d,'Из корня проекта запустите python lab3/lab3.py run. Исходные ряды, таблицы и результаты эксперимента описаны в lab3/README.md. Для повторной сборки этого отчёта нужны Pillow и python-docx: python lab3/make_report.py. На Windows с Microsoft Word параметр --pdf экспортирует также PDF.',12)
    cap(d,'Источник постановки: «ЛР 3 — Классификация филиалов», с. 1–2; фрагменты занятия 16 октября (00:35:40 и 00:42:15). Численные результаты получены программой по синтетическим данным.')
    d.save(dest)

def pdf(docx_path):
    if os.name!='nt': raise SystemExit('Параметр --pdf требует Microsoft Word для Windows.')
    sh=shutil.which('powershell.exe') or shutil.which('pwsh')
    if not sh: raise SystemExit('Не найден PowerShell.')
    script = """$ErrorActionPreference='Stop'; $w=$null; $d=$null
try {$w=New-Object -ComObject Word.Application; $w.Visible=$false; $w.DisplayAlerts=0
$d=$w.Documents.Open($env:LR3_REPORT_DOCX,$false,$true);$d.Repaginate()
$d.ExportAsFixedFormat($env:LR3_REPORT_PDF,17)
} finally {$save=0; if ($d) {$d.Close([ref]$save)}; if ($w) {$w.Quit([ref]$save)}}
"""
    env=dict(os.environ,LR3_REPORT_DOCX=str(docx_path.resolve()),LR3_REPORT_PDF=str(docx_path.with_suffix('.pdf').resolve()))
    subprocess.run([sh,'-NoProfile','-NonInteractive','-Command',script],check=True,env=env,timeout=180)

if __name__=='__main__':
    p=ArgumentParser(description=__doc__); p.add_argument('--pdf',action='store_true');p.add_argument('--out',type=Path,default=BASE.parent)
    a=p.parse_args();m=json.loads((RESULTS/'metrics.json').read_text(encoding='utf-8-sig'))
    dest=a.out/(STEM+'.docx');make(m,dest);print(dest)
    if a.pdf: pdf(dest);print(dest.with_suffix('.pdf'))
