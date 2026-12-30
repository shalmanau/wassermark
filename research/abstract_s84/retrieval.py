"""Known-transmission retrieval. The search function has no access to the emitted rows."""
import json
from pathlib import Path
import sys
import time


from wassermark.abstract_code import split
from wassermark.abstract_search import search
from research.abstract_s84.trial import Cache, dump


if __name__ == '__main__':
    work = Path(sys.argv[1])
    cache = Cache(Path(sys.argv[2]))
    corpus = json.loads((work/'corpus.json').read_text())
    answers = {x['id']:x['text'] for x in json.loads((work/'retold.json').read_text())}
    write = {x['id']:x for x in json.loads((work/'write.json').read_text())
             if x['method']=='sum' and x['seed']==2027}
    rows = []
    for doc in corpus:
        name = doc['id']
        source = split(' '.join(doc['sentences']))
        parts = split(answers[name])
        start = time.perf_counter()
        predictions = search(source,parts,cache)
        rows.append(dict(id=name,k=len(write[name]['ids']),length=len(parts),
                         value=write[name]['value'],predictions=predictions,
                         seconds=round(time.perf_counter()-start,3)))
    dump(work/'retrieval.json',rows)
    for col in rows[0]['predictions']:
        print(col,sum(x['predictions'][col]==x['value'] for x in rows))
