"""Generate client-side widths from the exact published prefix-code catalogue."""
from pathlib import Path
import json
from wassermark.meaning_frame import _RECORDS,_BY_BYTES

ROOT=Path(__file__).parent


def generate():
    ab=[]
    def index(s):
        if s not in ab:ab.append(s)
        return ab.index(s)
    groups={}
    for _,spec in _RECORDS:
        if spec.kind=='letters':
            group=groups.setdefault((index(spec.first),index(spec.tail)),{})
            group[spec.size]=min(spec.width,group.get(spec.size,spec.width))
    bounds=[[a,b,min(v),[v.get(i,0) for i in range(min(v),max(v)+1)]]
            for (a,b),v in groups.items()]
    model=json.loads((ROOT/'fit.json').read_text())['v4']['7']
    obj=dict(alphabets=ab,groups=bounds,utf8=[s.width for _,s in _BY_BYTES[1:]],coef=model['coef'],margin=model['margin'])
    return 'const sizeModel = '+json.dumps(obj,ensure_ascii=False,separators=(',',':'))+';'


if __name__=='__main__':
    source=ROOT.parents[1]/'src/wassermark/studio/main.js'
    js=source.read_text()
    line=next(x for x in js.split('\n') if x.startswith('const sizeModel = '))
    source.write_text(js.replace(line,generate()))
