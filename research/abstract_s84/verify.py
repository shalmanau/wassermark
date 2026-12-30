"""Audit the archived results and their linkage without model inference."""
from pathlib import Path
import hashlib
import json
from .stats import load
from wassermark.abstract_code import book,split

HERE = Path(__file__).parent


def verify():
    artifacts=json.loads((HERE/'hashes.json').read_text())
    for name,digest in artifacts.items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest,name
    rows=load('trials.json')
    assert len({(r['id'],r['seed'],r['method']) for r in rows})==288
    inputs={}
    for r in rows:
        key = (r['id'],r['seed'])
        assert inputs.setdefault(key,r['value'])==r['value']
        assert sorted(set(r['ids']))==r['ids']
        if r['method']!='blind':
            assert book(r['n'],r['method']!='plain').rank(r['ids'])%256==r['value']
    assert len(inputs)==72
    for name,answers in [('retrieval','retold'),('replication','reworded'),('dense_retrieval','recast')]:
        pred=load(name+'.json')
        obs=load(answers+'.json')
        index={x['id']:x['text'] for x in obs}
        assert len(obs)==len(index)==len(pred)==(16 if name=='replication' else 24)
        assert set(index)=={x['id'] for x in pred}
        for d in pred:
            assert len(split(index[d['id']]))==d['length']
            if name=='replication':
                assert d['value']==d['clean']
                assert not any(key.startswith(d['id']+'-') or key==d['id'] for key,_ in inputs)
            else:
                assert d['value']==inputs[d['id'],2027]
    print('Verified',len(artifacts),'files and',len(rows),'paired records')


if __name__=='__main__':
    verify()
