"""Public support inventory. No key and no model generations required."""
from __future__ import annotations

from itertools import product

from wassermark import cities as c,event_extra as e,grammar_structure as gs,grammar_verb as gv
from wassermark.daylight_reader import cues

from .pilot import fixed_file,HERE


def words(s):
    return set(c.TOKENS.findall(c.normalize(s)))


def intersections(alphabet):
    by_role={}
    for word in sorted(alphabet):
        for j,s in enumerate(gv.extract(word)):
            if s:
                by_role[j]=by_role.get(j,0)+1
    return dict(words=len(alphabet),roles={str(j):by_role[j] for j in sorted(by_role)},
                time=sorted(gs.TIME_WORDS&alphabet))


def inventory():
    assert not any(gv.extract(" ".join(gs.TIME_WORDS)))
    e_all=set(e.aliases())
    # Include every lexical value, every slot position, and the empty fillers.
    for lang in ("en","ru"):
        for t in (*range(e.Q),None):
            e_all.update(words(e.render([(t,t,t)]*4,lang)))
    a=intersections(e_all)
    assert len(a["roles"])<=3
    g=set(c.vocabulary()[1])
    out={}
    for i,lang in enumerate(c.LANGS):
        template=words(c.render((0,1,48,49),lang))-g
        actual=template|{c.normalize(r["names"][i]) for r in c.vocabulary()[0]}
        out[lang]=intersections(actual)
        g.update(template)
    b=intersections(g)
    assert len(b["roles"])<=4 and not b["time"]
    # Reconstruct the union explicitly to avoid relying on templates being disjoint.
    geographic=set(c.vocabulary()[1])
    for lang in c.LANGS:
        geographic.update(words(c.render((0,1,48,49),lang)))
    assert g==geographic
    lex=set(gv.ge._load()[1])|set(gv._lookup())
    norm={c.normalize(k) for k in lex}
    assert all(gv.extract(k)==gv.extract(c.normalize(k)) for k in lex)
    assert not norm&gs.TIME_WORDS
    examples=set()
    n=0
    for i,lang,style,v in product(range(gv.ge.Q),("en","ru"),range(3),range(gv.V)):
        row=(i,)*6+(v,)
        text=gs.render(row,lang,style)
        surface=words(text)
        assert surface&gs.TIME_WORDS
        obs,cost=gs.public(text)
        assert 0<cost<=.001 and obs==tuple(frozenset({x}) for x in row)
        examples.update(surface)
        n+=1
    # Cover all three genders in the noun-adjective and verb agreement tables.
    for col in gv.ge._load()[0]:
        for entry in col:
            for t in entry.get("forms",[]):
                examples.update(words(t))
    assert not examples&cues()
    assert not norm&cues()
    return dict(events=a,cities=b,issued_cities=out,
                grammar=dict(n_classes=len(gv.CAPACITY),all_words=len(lex),normalized=len(norm),
                             daylight_overlap=sorted(norm&cues()),probes=n,
                             time_aliases=sorted(gs.TIME_WORDS)))


if __name__=="__main__":
    result=inventory()
    print(result)
    fixed_file(HERE/"route.json",result)
