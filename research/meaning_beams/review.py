"""Generate blind pairs and a manifest for checking technical and linguistic outcomes."""
from pathlib import Path
import random
import sys
import json
from hashlib import sha256

HERE=Path(__file__).parent
def digest(s):
    return sha256(s.encode()).hexdigest()


def prepare(work):
    folder=work/'beams148'
    data=json.loads((folder/'beam.json').read_text())
    source={v['id']:v['text'] for name in ('test','testlong')
            for v in json.loads((work/(name+'.json')).read_text())}
    pairs=[]
    labels={}
    for row in data['items']:
        original=source[row['id']]
        assert digest(original)==row['original']
        if 'one' not in row['files']:continue
        for mode in ('R','P1'):
            name=row['id']+'-one-'+mode
            marked=(folder/(name+'.txt')).read_text()
            assert digest(marked)==row['files']['one'][mode]['sha']
            code=digest('beam148'+marked)[:10]
            pairs.append(dict(code=code,source=original,result=marked))
            labels[code]=name
    random.Random(21763).shuffle(pairs)
    target=work/'review148'
    target.mkdir(exist_ok=True)
    full=''.join(json.dumps(q,ensure_ascii=False)+'\n' for q in pairs)
    (target/'pairs.jsonl').write_text(full)
    (HERE/'labels.json').write_text(json.dumps(dict(sha256=digest(full),items=labels),indent=2)+'\n')
    print(len(labels),digest(full))


if __name__=='__main__':prepare(Path(sys.argv[1]))
