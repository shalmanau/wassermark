
from .morph import fragments, frozen_intervals, moves, render
from .order import Prior, blocks
from .news import comparable, valid, serial, unserial, ATOM
from .test_stream import groups
from research.prose_model.trees import Node


def test_spacing_and_case():
    a = "Зимой шёл снег.\n\nВ поле был туман."
    b = "Снег шёл зимой.\n\nТуман был в поле."
    assert valid(a,b)
    for c in ("Снег шёл зимой!\n\nТуман был в поле.",
              "Снег шёл зимой.\nТуман был в поле.",
              "Снег шел зимой.\n\nТуман был в поле.",
              "Снег Шёл зимой.\n\nТуман был в поле.",
              "снег шёл зимой.\n\nТуман был в поле."):
        assert not valid(a,c)
    assert not comparable("С 1999 по 2001 год.","С 2001 по 1999 год.")
    assert not comparable("Он шёл, я ждал.","Он, шёл я ждал.")
    assert comparable("В лесу 12 птиц.","12 птиц в лесу.")
    assert comparable("В лесу было 12 птиц.","Было 12 птиц в лесу.")
    assert not comparable("Мы ждали МГУ.","Мы ждали мГУ.")
    assert unserial(serial(groups()))==groups()


def test_blocks_and_formatting():
    line = "В лесу росла сосна."
    tree = [Node(word,word.lower(),pos,feats,parent,role) for (word,pos,feats,parent,role) in (
        ("В","ADP","_",1,"case"),("лесу","NOUN","Case=Loc",2,"obl"),
        ("росла","VERB","VerbForm=Fin",-1,"root"),("сосна","NOUN","Case=Nom",2,"nsubj"),
        (".","PUNCT","_",2,"punct"))]
    seq, = blocks(tree)
    assert [(b.start,b.stop) for b in seq]==[(0,2),(2,3),(3,4)]
    prior = Prior()
    assert prior.probability(*seq[:2])==0.5
    prior.add(tree)
    assert prior.probability(*seq[:2])>0.5
    orders = [v for v,_,_ in moves(tree,prior)]
    assert (2,3,0,1,4) in orders
    forms = [render(line,list(ATOM.finditer(line)),tree,z,False) for z in orders]
    assert "Росла сосна в лесу." in forms
    assert all(comparable(line,s) for s in forms)


def test_quote_boundaries():
    line = '«Жду.  Потом зайду». \n\nОн вернулся. "А дальше? Я здесь!"'
    assert "".join(fragments(line))==line
    assert [line[i:j] for i,j in frozen_intervals(line)]==['«Жду.  Потом зайду»', '"А дальше? Я здесь!"']
