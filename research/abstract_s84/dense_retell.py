"""Reconstruct the material for the free retelling and evaluate it if supplied."""
from pathlib import Path
import json
import sys
import numpy as np
from wassermark.abstract_code import split
from wassermark.abstract_dense import codebook,read
from wassermark.abstract_search import words
from collections import Counter
from research.abstract_s84.trial import Cache,HERE,dump


def score(source, obs, encode):
    x,y = encode(source),encode(obs)
    table = codebook(source)
    try:
        regular = read(table,y@x.T)
    except ValueError:
        regular = None
    sim = x @ encode(obs+[a+' '+b for a,b in zip(obs,obs[1:])]).T
    terms = list(map(words,source))
    vocab = words(' '.join(obs))
    df = Counter(w for t in terms for w in t)
    def cov(t):
        weights = {w:np.log((len(source)+1)/(df[w]+1)) for w in sorted(t)}
        return sum(a for w,a in weights.items() if w in vocab)/max(1e-8,sum(weights.values()))
    def z(a):
        return (a-a.mean())/max(1e-8,a.std())
    lexical = z(np.array(list(map(cov,terms))))
    semantic = z(sim.max(axis=1))
    indicators = np.zeros((256,len(source)))
    for i,ids in enumerate(table):
        indicators[i,list(ids)] = 1.
    indicators -= indicators.mean(axis=1,keepdims=True)
    indicators /= np.linalg.norm(indicators,axis=1,keepdims=True)
    return dict(regular=regular,words=int((indicators@lexical).argmax()),
                meaning=int((indicators@semantic).argmax()),
                both=int((indicators@(semantic+lexical)).argmax()))


if __name__ == '__main__':
    work=Path(sys.argv[1])
    docs = {x['id']:split(' '.join(x['sentences'])) for x in json.loads((work/'corpus.json').read_text())}
    base = json.loads((HERE/'dense_results.json').read_text())
    raw = [dict(id=d['id'],summary=' '.join(docs[d['id']][j] for j in d['ids'])) for d in base]
    dump(work/'dense_stories.json',raw)
    if len(sys.argv)>2:
        cache=Cache(Path(sys.argv[2]))
        obs={r['id']:split(r['text']) for r in json.loads((work/'recast.json').read_text())}
        assert set(docs)==set(obs)
        result=[]
        for d in base:
            key=d['id']
            result.append(dict(id=key,value=d['value'],length=len(obs[key]),
                               predictions=score(docs[key],obs[key],cache)))
        dump(work/'dense_retrieval.json',result)
        for col in result[0]['predictions']:
            print(col,sum(x['predictions'][col]==x['value'] for x in result))
