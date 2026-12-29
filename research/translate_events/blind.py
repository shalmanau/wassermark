"""Verify the frozen translation job. Blind the translator labels for a small paired review."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import sys
from .tasks import HERE,rows

DIGEST="c7a85f5d0b70a5d5374439c4fed4237d0a59172b77a93d7239c4adda8c6d63e0"
SOURCE=HERE.parent/"independent_editor"/"outputs.jsonl"

def load(root):
    run=json.loads((root/'run.json').read_bytes())
    spec=json.loads((HERE/'source.json').read_bytes())
    assert run['revision']==spec['revision'] and run['model']==spec['repo']
    assert run['n']==528 and run['batch']==12 and run["transformers"]=="4.57.6"
    assert len(run['batches'])==44 and sum(x['rows'] for x in run['batches'])==528
    expected=rows()
    packet=(HERE/'gpu_input.jsonl').read_bytes()
    assert [json.loads(row) for row in packet.splitlines()]==expected
    assert sha256(packet).hexdigest()==run['data']==DIGEST
    data=[json.loads(s) for s in (root/'outputs.jsonl').read_bytes().splitlines()]
    result={r['id']:r for r in data}
    assert sorted(result)==list(range(528)) and len(data)==528
    for inp in expected:
        out=result[inp['id']]
        assert out['limit']==inp['limit'] and 0<=out['tokens']<=out['limit']
        assert 0<out['prompt']<=run['batches'][out['batch']]['prefix']
    return run,result


def audit():
    rng=np.random.default_rng(633499)
    chosen=[2*i+j for i in [24,25,48,49,96,97] for j in (0,1)]
    a,b=rng.permutation(chosen).tolist(),rng.permutation(chosen).tolist()
    result=[]
    for i in range(0,12,3):
        part=[]
        for k in a[i:i+3]:
            variants=[('mt',k),('phi',4*(k//2)+1+(k%2))]
            rng.shuffle(variants)
            part.append((k,variants))
        for k in b[i:i+3]:
            part.append((k+264,[('mt',k+264)]))
        rng.shuffle(part)
        result.append(part)
    return result


def grades(directory):
    values={}
    for i,part in enumerate(audit()):
        words=(directory/f"r{i+1}.txt").read_text().split()
        assert len(words)==9
        for w,j in zip(words,[x for _,cases in part for x in cases],strict=True):
            assert len(w)==3 and set(w)<={"0","1"}
            assert j not in values
            values[j]=w
    return values


def pack(root,dest):
    run,result=load(root)
    dest.mkdir(exist_ok=True,parents=True)
    inputs=rows()
    prev={r['id']:r for r in map(json.loads,SOURCE.read_bytes().splitlines())}
    rubric=("Проверь девять переводов в порядке файла. Для каждого поставь три бинарные оценки. "
            "Первая — сохранены все имена, города, заказы и их связи. Вторая — естественный "
            "законченный текст без серьёзных языковых ошибок и тяжёлых калек. Третья — "
            "переведён весь текст, нет вставок. За синонимы и разумные транслитерации "
            "оценку не снижать. В rN.txt запиши одну строку с девятью группами по три "
            "цифры через пробел.")
    for i,part in enumerate(audit()):
        parts=[rubric]
        counter=0
        for j,cases in part:
            parts.append("Исходник. "+inputs[j]['input'])
            for src,case in cases:
                text=(result if src=='mt' else prev)[case]['text']
                counter+=1
                parts.append(f"{counter}. {text}")
        assert counter==9
        (dest/f"{i+1}.txt").write_text("\n\n".join(parts)+"\n")
    print("prepared",36,"of",run['n'],"editor seconds",run['elapsed_s'])


if __name__=="__main__":
    pack(*map(Path,sys.argv[1:]))
