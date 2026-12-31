from pathlib import Path
import json
import random
from hashlib import sha256
import sys
HERE=Path(__file__).parent
def hashdoc(text):
    return sha256(text.encode()).hexdigest()


def prepare(w):
    rows=json.loads((HERE.parent/'meaning_referee/labels.json').read_text())['labels']
    data=[]
    labels={}
    for r in rows:
        if r['group']!='web146' or not r['code']:continue
        txt=(w/'web146'/(r['id']+'-'+r['message']+'.txt')).read_text()
        assert hashdoc('fbc146'+r['id']+txt)[:10]==r['code']
        code=hashdoc('f151-'+txt)[:9]
        data.append(dict(code=code,text=txt))
        labels[code]=r['code']
    assert len(labels)==len(data)==33
    random.Random(190013).shuffle(data)
    q=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in data)
    (w/'news151').mkdir(exist_ok=True)
    (w/'news151/inputs.jsonl').write_text(q)
    (HERE/'index.json').write_text(json.dumps(dict(sha256=hashdoc(q),codes=labels),indent=2)+'\n')


if __name__=='__main__':prepare(Path(sys.argv[1]))
