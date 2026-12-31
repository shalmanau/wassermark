"""Validate all remote jobs and publish one complete cache per document and width."""
from collections import defaultdict, Counter
import json
import math
from pathlib import Path
import sys

from .prepare import all_edits, cachepath, documents, phrases, read_cache, src_id


def ingest(w, remote, destination):
    rows = list(documents(w))
    bank = all_edits(w)
    expected = {}
    for doc in rows[5:]:
        options = list(phrases(doc,bank[doc['id']]))
        support = sum(math.log2(len(o)) for i,a,s,o in options)
        keys = {src_id(phrase) for _,_,_,o in options for phrase,_ in o}
        for width in ((1,3) if support>=52 else (1,)):
            expected[doc['id'],width] = keys
    actual = defaultdict(dict)
    failures = defaultdict(list)
    for name,width,digest,result in map(json.loads,(remote/'views.jsonl').read_text().splitlines()):
        key = (name,width)
        if key not in expected or digest not in expected[key]:
            raise ValueError('unexpected sentence or view')
        if result is None:
            failures[key].append(digest)
        if digest in actual[key] or (result is not None and not isinstance(result,str)):
            raise ValueError('failed or duplicate inference')
        actual[key][digest] = result
    timing = json.loads((remote/'timing.json').read_text())
    if timing['counts'] != {n+'-'+str(width):len(keys) for (n,width),keys in expected.items()}:
        raise ValueError('incompatible runtime counts')
    if set(expected) != set(actual) or any(set(actual[k])!=keys for k,keys in expected.items()):
        raise ValueError('incomplete inference')
    per_document = {}
    for (name,width),translations in actual.items():
        doc = {'id':name}
        path=cachepath(w,'k'+str(width),doc)
        path.parent.mkdir(parents=True,exist_ok=True)
        # A null response makes the entire pair unavailable. Do not mix
        # runtimes or pass through untranslated text as an apparent success.
        if failures[name,width]:
            per_document[name+'-'+str(width)] = dict(
                translated=len(translations)-len(failures[name,width]),overlap=0,
                different=0,unavailable=failures[name,width])
            continue
        reference=read_cache(cachepath(w,str(width),doc))
        reference.update(read_cache(cachepath(w,str(width)+'-alt',doc)))
        common=reference.keys() & translations.keys()
        per_document[name+'-'+str(width)] = dict(
            translated=len(translations),overlap=len(common),
            different=sum(reference[k]!=translations[k] for k in common))
        temp=path.with_suffix('.tmp')
        temp.write_text(''.join(json.dumps([k,v],ensure_ascii=False)+'\n' for k,v in translations.items()))
        temp.replace(path)
    timing['comparison']=per_document
    destination.write_text(json.dumps(timing,indent=2)+'\n')
    print(Counter({k:sum(r[k] for r in per_document.values()) for k in ('translated','overlap','different')}))


if __name__=='__main__':ingest(*map(Path,sys.argv[1:]))
