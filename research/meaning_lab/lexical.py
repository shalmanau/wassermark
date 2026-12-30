"""Generate context-dependent lexical proposals. No entry is deemed safe."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re
from .graph import KEEP, PROTECT, norm
from wassermark.meaning_text import Edit, WORD_RE
WORD = re.compile(r"[а-яё]{3,}",re.I)

class Graph:
    def __init__(self,path):
        import pymorphy3
        self.m = pymorphy3.MorphAnalyzer()
        self.graph = defaultdict(list)
        for row in json.loads(Path(path).read_bytes()):
            x,y = row['a'],row['b']
            self.graph[x].append((y,row))
            self.graph[y].append((x,row))
        self.parse=lru_cache(maxsize=24000)(self.m.parse)

    def form(self, tag, base):
        features = ('case','number','gender','tense','person','mood')
        req = {getattr(tag,k) for k in features if getattr(tag,k) is not None}
        if tag.case=='accs' and tag.animacy:
            req.add(tag.animacy)
        for other in self.parse(base):
            if (norm(other.normal_form)!=base or other.tag.grammemes & PROTECT or
                    other.tag.POS!= {'VERB':'INFN','ADJS':'ADJF','PRTF':'INFN',
                                     'PRTS':'INFN','GRND':'INFN'}.get(tag.POS,tag.POS)):
                continue
            if (other.tag.aspect!=tag.aspect or
                    tag.transitivity and tag.transitivity!=other.tag.transitivity):
                continue
            if tag.POS=='NOUN' and (tag.gender!=other.tag.gender or tag.animacy!=other.tag.animacy):
                continue
            if tag.POS in ('GRND','PRTF','PRTS','ADJS'):
                req.add(tag.POS)
            q = other.inflect(req) if req else other
            if q and q.tag.POS==tag.POS and all(getattr(tag,k)==getattr(q.tag,k) for k in features):
                return q.word
        return None

    def edits(self,s,limit=5):
        allowed = True
        barriers = re.compile(r'[«»“”"\[\]()]')
        offset = 0
        for match in WORD_RE.finditer(s):
            w = match.group()
            for b in barriers.findall(s[offset:match.start()]):
                allowed = b in '»”)]' or (b=='"' and not allowed)
            offset = match.end()
            if (not allowed or not WORD.fullmatch(w) or w[:1].isupper() and match.start()
                or w.isupper() or any(c in '-'+'‐–' for c in s[max(0,match.start()-1):match.start()]+s[match.end():match.end()+1])):
                continue
            x = self.parse(norm(w))[0]
            key = norm(x.normal_form)
            if x.tag.POS not in KEEP or x.tag.grammemes & PROTECT or x.score<.36:
                continue
            options = []
            for alt,r in self.graph.get(key,()):
                if alt.startswith('не')!=key.startswith('не'):continue
                if key.endswith(('ся','сь'))!=alt.endswith(('ся','сь')):continue
                y = self.form(x.tag,alt)
                if not y or norm(y)==norm(w) or min(len(y),len(w))<3:
                    continue
                conf = (r['shared']+r['syn']*.45+min(1,r['n']/30)*.5+r['q']+r['high']/r['n']*.6)
                if w[0].isupper():y=y.capitalize()
                options.append((Edit(match.start(),match.end(),y,5-conf*.8,'lex'),r))
            yield from sorted(options,key=lambda z:z[0].cost)[:limit]


if __name__ == '__main__':
    import sys
    graph,corpus,out = map(Path,sys.argv[1:])
    system = Graph(graph)
    result=[]
    for doc in json.loads(corpus.read_bytes())[:6]:
        examples = []
        paths = set()
        for i,s in enumerate(doc['sentences']):
            for e,r in system.edits(s):
                pos=(i,e.start)
                if pos not in paths:
                    examples.append(s[e.start:e.end]+'→'+e.text)
                paths.add(pos)
                result.append(dict(doc=doc['id'],i=i,s=s,start=e.start,end=e.end,b=e.text,score=e.cost,meta=r))
        print(doc['id'],len(paths),len(result),' '.join(examples[:12]),flush=True)
    out.write_text(json.dumps(result,ensure_ascii=False)+'\n')
