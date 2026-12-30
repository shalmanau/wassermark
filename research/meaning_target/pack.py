"""Public dev sample only. Select editable spans before asking a text model."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import re
from collections import Counter

from scripts.pack_kernel import build
from wassermark.meaning_editor import sentences, _LOCKED
from wassermark.meaning_syntax import _TOKEN,_load,_subtree

PROMPT="""Замени только текст между знаками [ и ] в одном предложении. Дай до двух вариантов. Каждый из них должен точно сохранять смысл всех слов и естественно звучать в этом предложении. Сохрани время, вид, степень уверенности, управление, падеж, согласование, интонацию и стиль. Разрешены короткий синоним или равнозначный оборот.
Пиши только замены, без скобок, объяснения и остального предложения. Разделитель вариантов |. Если равнозначной замены нет, ответь одним дефисом.
Пример
Ветер усилился [к вечеру].
ближе к вечеру | под вечер
Пример
Жители [помогли] спасателям.
оказали помощь
Пример
Они встречаются [пять] раз в неделю.
-
Предложение"""
SPLIT={'pilot':[0,3],'more':[1,2,4,5]}


def inputs(s,parser):
    found=set()
    for pos,sent in sentences(s):
        spans=[m.span() for m in _LOCKED.finditer(sent)]
        tok=list(_TOKEN.finditer(sent))
        if not (4<=len(tok)<=88):continue
        tree=parser.parse(tuple(m.group() for m in tok))
        for i,node in enumerate(tree):
            if node.pos not in ('VERB','ADV','NOUN','ADJ','AUX','SCONJ','ADP'):continue
            groups=[(i,),_subtree(tree,i)]
            if node.pos in ('VERB','AUX'):
                for j,child in enumerate(tree):
                    if child.head!=i or child.rel not in ('obj','obl','aux','cop','advmod'):continue
                    span=_subtree(tree,j)
                    if not span:continue
                    groups.append(tuple(range(min(i,span[0]),max(i,span[-1])+1)))
            for group in groups:
                if not 1<=len(group)<=5:continue
                if any(tree[j].pos in ('NUM','PROPN','PUNCT','SYM','X') or tree[j].named for j in group):continue
                a,b=tok[group[0]].start(),tok[group[-1]].end()
                if any(x<b and a<y for x,y in spans):continue
                q=sent[a:b]
                if len(q)<3 or not re.fullmatch('[А-ЯЁа-яё][а-яё -]*[а-яё]',q):continue
                if (pos+a,pos+b) in found:continue
                found.add((pos+a,pos+b))
                yield pos,a,b,sent,node.pos


def tasks(source,folder,split):
    parser=_load('ru',folder)
    index=json.loads(Path('research/meaning_studio/dev.json').read_text())
    for i,(row,check) in enumerate(zip(json.loads(source.read_text()),index,strict=True)):
        if i not in SPLIT[split]:continue
        text=row.pop('text')
        if row!=check or sha256(text.encode()).hexdigest()!=check['sha256']:
            raise ValueError('only the registered public dev documents')
        for p,a,b,s,tag in inputs(text,parser):
            yield dict(id=f"{row['id']}/{p}/{a}/{b}/{tag}",
                       input=s[:a]+'['+s[a:b]+']'+s[b:],instruction=PROMPT,limit=32)


def pack(src,folder,dest,split,user):
    opts=json.loads(Path('research/rewriter4/gpu.json').read_text())
    data=dest.parent/('m131-'+split+'.jsonl')
    rows=list(tasks(src,folder,split))
    print(len(rows),Counter(r['id'].split('/')[0] for r in rows))
    data.parent.mkdir(parents=True,exist_ok=True)
    data.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    opts['args'][-1]=sha256(data.read_bytes()).hexdigest()
    print(opts['args'][-1],len(data.read_text().splitlines()),flush=True)
    build(dest,user,'wassermark-target-'+split,data={'questions.jsonl':data},**opts)


if __name__=='__main__':pack(*map(Path,sys.argv[1:4]),*sys.argv[4:])
