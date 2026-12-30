"""Construct an inflectable candidate graph from the NMT pilot, with independent support."""
from collections import defaultdict, Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sqlite3

KEEP = {'ADJF','ADVB','VERB','INFN','ADJS','NOUN','GRND','PRTF','PRTS','COMP'}
PROTECT = frozenset('Name Surn Patr Geox Orgn UNKN Erro Abbr Init Slng Infr Arch Trad Prdx Apro Anum Poss Ques Dmns Prnt Coll V-be Af-p'.split())
RUS = re.compile(r"[а-яё]{3,}")


def norm(word):
    return word.casefold().replace("ё","е")


def nets(folder):
    signs=defaultdict(set)
    for n,(db,table) in enumerate((("ruwordnet.db","sense"),("wikiwordnet.db","synsets"))):
        with sqlite3.connect((folder/db).resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as conn:
            conn.execute('PRAGMA trusted_schema = OFF')
            for ix,w in conn.execute("SELECT synset_id,lemma FROM "+table):
                if w and RUS.fullmatch(norm(w)):
                    signs[norm(w)].add((n,ix))
    return signs


def make(source, resources, target, lexical):
    import pymorphy3
    import pyarrow.parquet as pq
    m=pymorphy3.MorphAnalyzer()
    signatures = nets(resources)
    @lru_cache(maxsize=90000)
    def parse(w):
        return m.parse(w)[0]
    lemmas = defaultdict(set)
    def canon(w):
        return norm(parse(w).normal_form)
    for rec in pq.read_table(lexical,columns=['word','synonyms']).to_pylist():
        if not RUS.fullmatch(norm(rec['word'])):continue
        for other in rec['synonyms']:
            if RUS.fullmatch(norm(other)):
                lemmas[norm(rec['word'])].add(norm(other))
    pieces = defaultdict(Counter)
    for u,v,aa,bb,h,s in json.loads(source.read_bytes()):
        if not RUS.fullmatch(u) or not RUS.fullmatch(v):continue
        a,b = parse(u),parse(v)
        if a.tag.POS not in KEEP or a.tag.POS!=b.tag.POS or canon(u)==canon(v):continue
        if PROTECT & (a.tag.grammemes|b.tag.grammemes):continue
        if (a.tag.grammemes ^ b.tag.grammemes) - {'Qual','tran','intr','Subx'}:continue
        key = tuple(sorted((canon(u),canon(v))))
        n1,n2 = (aa,bb) if key[0]==canon(u) else (bb,aa)
        pieces[key].update(a=n1,b=n2,high=h,total=s*(aa+bb),forms=1)
    results = []
    for (a,b),c in pieces.items():
        total = c['a']+c['b']
        share = len({v[0] for v in signatures[a]&signatures[b]})
        syn = int(b in lemmas[a])+int(a in lemmas[b])
        if not ((c['high'] and min(c['a'],c['b'])>0) or share or syn):continue
        results.append(dict(a=a,b=b,n=total,x=c['a'],y=c['b'],high=c['high'],q=round(c['total']/total,4),
                            forms=c['forms'],shared=share,syn=syn))
    results.sort(key=lambda r:(-r['n'],r['a'],r['b']))
    target.write_text(json.dumps(results,ensure_ascii=False,separators=(',',':'))+'\n')
    print(len(results),sum(r['shared']>0 for r in results),sum(r['syn']>0 for r in results),
          hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == '__main__':
    import sys
    make(*map(Path,sys.argv[1:]))
