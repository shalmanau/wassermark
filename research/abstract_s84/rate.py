"""S84-B4. Read using only vectors of observed sentences, seed and width."""
import sys
import json
from pathlib import Path
from .trial import attacks, Cache, dump
from .dense_trial import replace
from wassermark import abstract_blind as blind
from wassermark.abstract_code import split


def main(work,encoder):
    cache = Cache(encoder)
    mt = {lang:json.loads((work/f'{lang}-mt.json').read_text()) for lang in ('ru','en')}
    docs = {x['id']:x['sentences'] for x in json.loads((work/'corpus.json').read_text())}
    rows = []
    for r in json.loads((work/'write.json').read_text()):
        if r['method']!='blind':
            continue
        source = docs[r['id']]
        x = cache(split(' '.join(source)))
        for bits in (4,8):
            value = r['value'] % (1<<bits)
            ids = blind.encode(x,value,bits,len(r['ids']),r['seed'])
            if bits==8:
                assert list(ids)==r['ids']
            chosen = [source[i] for i in ids]
            cond = dict(attacks(chosen,{'mt':mt[r['lang']]}))
            cond['replace'] = replace(chosen,r['lang'])
            reads = {name:blind.decode(cache(parts),bits,r['seed']) if len(parts)>=2 else None
                     for name,parts in cond.items()}
            rows.append(dict(id=r['id'],seed=r['seed'],value=value,bits=bits,read=reads))
    dump(work/'rate.json.results',rows)
    for bits in (4,8):
        print(bits,{a:sum(t['read'][a]==t['value']==t['read']['clean'] for t in rows if t['bits']==bits)
                    for a in rows[0]['read']})


if __name__ == '__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
