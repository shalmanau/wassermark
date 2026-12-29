"""Small, interpretable transductions. Fixed before the fresh biographies.

A proposal is a span and its realization. Optional inflection is conditioned
on the source parse and on an unambiguous resulting surface, never on a key.
"""
from __future__ import annotations

from research.prose_model.order import case
from research.prose_model.trees import descendants, contiguous

from .resources import normalize, parses


TIME = (
    ("впервые", "в первый раз"), ("однажды", "как-то раз"),
    ("поначалу", "сперва", "сначала"), ("затем", "потом"),
    ("раньше", "прежде"), ("позднее", "позже"),
    ("иногда", "порой"),
    ("по сей день", "до сих пор"), ("с тех пор", "с того времени"),
    ("в детстве", "в детские годы"), ("с детства", "с детских лет"),
    ("в юности", "в юные годы"),
    ("по утрам", "утрами"), ("по вечерам", "вечерами"),
    ("каждый день", "ежедневно"), ("каждую неделю", "еженедельно"),
    ("каждый год", "ежегодно"), ("каждый месяц", "ежемесячно"),
    ("в дни каникул", "на каникулах"),
    ("в свободное время", "на досуге"),
)
# Only members whose scope can be kept explicit at this site.
START_ONLY = {"поначалу","сперва","сначала","затем","потом","после этого","раньше",
              "прежде","позднее","позже","по сей день","до сих пор","иногда","порой"}
PLACES = set(("здание дом двор площадь дорога остановка вокзал станция море озеро река "
              "школа гараж театр мост завод рынок магазин библиотека институт клуб сад "
              "университет училище мастерская город музей больница порт парк стадион "
              "забор лес деревня городок поселок река фабрика домик").split())
KIN = (("мама","мать"),("дочка","дочь"),("папа","отец"),("дедушка","дед"))
PRED = (
    (("пытаться","стараться"),"inf"),
    (("разрешить","позволить"),"inf"),
    (("начать","стать"),"impf"),
    (("вернуться","возвратиться"),"place"),
    (("перебраться","переехать"),"place"),
)
CASES = {"Nom":"nomn","Gen":"gent","Dat":"datv","Acc":"accs","Ins":"ablt","Loc":"loct"}
FRAME_INDEX = {s.split()[0]:[] for row in TIME for s in row}
for row in TIME:
    for s in row:
        for alt in row:
            if s!=alt:
                FRAME_INDEX[s.split()[0]].append((tuple(s.split()),alt))


def title(t):
    return t[:1].upper()+t[1:]


def _change_case(node,goal):
    allowed = {"NOUN":"NOUN","ADJ":"ADJF","DET":"ADJF"}.get(node.pos)
    if not allowed or case(node) not in CASES:
        return None
    opts = set()
    for p in parses(node.text.casefold()):
        if (p.tag.POS!=allowed or p.tag.case!=CASES[case(node)]
                or normalize(p.normal_form)!=normalize(node.lemma)):
            continue
        if p.tag.number == "plur" and "Number=Sing" in node.feats:
            continue
        q = p.inflect({goal})
        if q and q.tag.case==goal:
            opts.add(q.word)
    return opts.pop() if len(opts)==1 else None


def _swap_lemma(node,pairs,pos):
    src = normalize(node.lemma)
    alt = next((b if src==a else a for a,b in pairs if src in {a,b}),None)
    if not alt:
        return None
    opts = set()
    for p in parses(node.text.casefold()):
        if normalize(p.normal_form)!=src or p.tag.POS!=pos:
            continue
        if pos=="NOUN" and CASES.get(case(node))!=p.tag.case:
            continue
        fields = ("number","case","gender","animacy") if pos=="NOUN" else (
            "number","person","gender","tense","mood","aspect")
        wanted = {getattr(p.tag,k) for k in fields if getattr(p.tag,k) and k!="aspect"}
        for q in parses(alt):
            if normalize(q.normal_form)!=alt:
                continue
            if pos=="VERB" and q.tag.POS!="INFN" or pos=="NOUN" and q.tag.POS!="NOUN":
                continue
            r = q.inflect(wanted)
            if r and all(getattr(r.tag,k)==getattr(p.tag,k) for k in fields):
                opts.add(r.word)
    return opts.pop() if len(opts)==1 else None


def near(tree,i,goal):
    """Only uncoordinated, contiguous and unambiguously inflectable NPs."""
    head = tree[i].head
    if head<=i or head-i>3:
        return
    n = tree[head]
    span = descendants(tree,head)
    if tree[i].text.casefold()=="у" and (n.head<0 or tree[n.head].lemma not in {
            "жить","вырасти","стоять","находиться","гулять","встретить","встретиться","расти",
            "сидеть","ждать","остановиться","располагаться","родиться","строить"}):
        return
    if not (n.pos=="NOUN" and normalize(n.lemma) in PLACES and contiguous(span)
            and max(span)==head and min(span)==i):
        return
    seq = tree[i+1:head+1]
    if not all(case(t)=="Gen" for t in seq):
        return
    forms = [_change_case(t,goal) for t in seq]
    if all(forms):
        yield head+1," ".join(forms)


def templates(tree):
    norm = tuple(normalize(n.text) for n in tree)
    for i,n in enumerate(tree):
        w = norm[i]
        affix = (lambda form: title(form) if not i else form)
        if i and norm[i-1] in {"не","именно","только","лишь","особенно","еще","даже","самый"}:
            continue
        for match,alt in FRAME_INDEX.get(w,()):
            if norm[i:i+len(match)]!=match or (i and w in START_ONLY and norm[i-1] not in {",","и","а"}):
                continue
            if w=="впервые" and norm[i+1:i+3]==("в","жизни"):
                continue
            yield i,i+len(match),affix(alt),"time"
        if (n.pos=="NOUN" and n.text.islower() and "Number=Sing" in n.feats
                and not (i+1<len(tree) and tree[i+1].text.istitle())):
            if (form:=_swap_lemma(n,KIN,"NOUN")):
                yield i,i+1,affix(form),"family"
        if n.finite and n.pos=="VERB" and n.text.islower():
            children = [m for m in tree if m.head==i]
            for pair,req in PRED:
                if normalize(n.lemma) not in pair:
                    continue
                if req in {"impf","inf"}:
                    if not any(t.rel in {"xcomp","ccomp"} and "VerbForm=Inf" in t.feats and
                               (req=="inf" or "Aspect=Imp" in t.feats) for t in children):
                        continue
                elif req=="place":
                    if (norm[i+1:i+2] not in {("в",),("на",),("домой",),("из",)}
                            or not any(t.rel in {"obl","advmod"} for t in children)):
                        continue
                else:
                    continue
                if (form:=_swap_lemma(n,(pair,),"VERB")):
                    yield i,i+1,affix(form),"verb"
        if n.pos=="ADP" and w in {"у","возле","около"}:
            for stop,form in near(tree,i,"ablt"):
                if form.startswith(("с","з","ш","щ","ж")):
                    continue
                yield i,stop,affix("рядом с "+form),"case"
            for stop,form in near(tree,i,"gent"):
                yield i,stop,affix(("возле " if w!="возле" else "у ")+form),"case"
        if w=="в" and i+2<len(tree) and norm[i+2]=="лет" and tree[i+1].pos=="NUM":
            if tree[i+1].text.isdigit():
                yield i,i+3,affix("в возрасте "+norm[i+1]+" лет"),"age"
            elif (form:=_inflect_num(tree[i+1])):
                yield i,i+3,affix("в возрасте "+form+" лет"),"age"
        if w=="чтобы" and i==0 and i+1<len(tree) and "VerbForm=Inf" in tree[i+1].feats:
            yield i,i+1,"Для того чтобы","goal"
        if w=="хотя" and norm[i+1:i+2]==("бы",) and i and norm[i+2:i+3] in {("на",),("раз",)}:
            yield i,i+2,"хоть","focus"
        if w=="я" and n.rel=="nsubj" and n.head==i+1 and i<=3 and "Person=1" in tree[n.head].feats:
            if ("Number=Sing" in tree[n.head].feats and tree[n.head].rel=="root"
                    and sum(t.finite for t in tree)==1 and len(descendants(tree,i))==1):
                yield i,i+2,affix(tree[n.head].text),"subject"


def _inflect_num(node):
    forms = set()
    for p in parses(node.text.casefold()):
        if p.tag.POS=="NUMR" and p.tag.case in {"nomn","accs"}:
            if (q:=p.inflect({"gent"})):
                forms.add(q.word)
    return forms.pop() if len(forms)==1 else None
