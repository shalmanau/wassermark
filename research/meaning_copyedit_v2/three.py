"""Re-read all combinations of fresh contextual single-word substitutions."""
from itertools import combinations
from collections import Counter
import json
from pathlib import Path
import sys
from .score import HERE,api,edit,load,hashdoc,words
from wassermark.meaning_editor import sentences
from wassermark.meaning_text import WORD_RE


def verify(work,port):
    folder=work/'news151'
    original=(folder/'inputs.jsonl').read_text()
    assert hashdoc(original)==load(HERE/'index.json')['sha256']
    data=load(HERE/'result.json')['rows']
    editors=(HERE/'three.jsonl').read_text().splitlines()
    matched={r['code']:r for r in data}
    summary={}
    rows=[]
    for blob,raw in zip(original.splitlines(),editors,strict=True):
        doc,updates=map(json.loads,(blob,raw))
        code=updates['code']
        assert code==doc['code']
        cover=doc['text']
        v=matched[code]
        mode=v['method']
        row=dict(code=code,method=mode,trials=[])
        parts=list(sentences(cover))
        alphabet=words(cover)
        marks=list(WORD_RE.finditer(cover))
        assert len(marks)==len(alphabet)
        position=[]
        for pair in updates['edits']:
            new=words(edit(cover,[pair]))
            diff=[i for i,(a,b) in enumerate(zip(alphabet,new,strict=True)) if a!=b]
            assert len(diff)==1,(code,diff)
            point=marks[diff[0]].start()
            position.append(next(i for i,(a,s) in enumerate(parts) if a<=point<a+len(s)))
        assert 1<=len(position)<=3
        row.update(positions=position)
        for k in range(1,len(position)+1):
            for indexes in combinations(range(len(position)),k):
                final=edit(cover,[updates['edits'][i] for i in indexes])
                assert sum(a!=b for a,b in zip(alphabet,words(final),strict=True))==k
                q=api(port,'reveal',text=final)
                status=('exact' if q.get('message')==v['message'] else
                        'wrong' if q['ok'] else 'tentative' if 'possible'in q else 'absent')
                distinct=len({position[i] for i in indexes})
                trial=dict(indexes=indexes,sentences=distinct,sha256=hashdoc(final),status=status)
                row['trials'].append(trial)
                for g in ('all',mode):
                    counter=summary.setdefault(g,{}).setdefault(k,Counter())
                    counter['n']+=1
                    counter[status]+=1
                    if distinct<k:counter['shared']+=1
        rows.append(row)
    assert len(rows)==len(data)==33
    print(json.dumps(summary))
    (HERE/'three_result.json').write_text(json.dumps(dict(summary=summary,rows=rows),ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':verify(Path(sys.argv[1]),int(sys.argv[2]))
