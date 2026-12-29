"""Integrity checks, no model answers or decoding labels on stdout."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import numpy as np
from .tasks import HERE,cases,rows


DIGEST="cf2b3eae94666601a160cbb77964e928aaa127c1ca3eff9286212e5224de7c4b"
RUBRIC="""Проверь восемь независимых переводов между английским и русским. До оценивания
открывай только свой N.txt. Сохрани рядом rN.txt, одну строку из восьми групп по три
двоичные цифры через пробел в порядке заданий. Три независимых критерия ниже.
1. Сохранены физическое объяснение, верные полушария и все четыре места. Считай
обычную транслитерацию или вариант названия допустимыми, но не явную подмену места.
Потеря одного из четырёх, ошибка в знаке сравнения или смена механизма — потеря смысла.
2. Естественный законченный текст для школьника на нужном языке без существенных языковых
ошибок, незаконченной мысли или непонятных оборотов. Не требуй определённой пунктуации.
3. Выполнен именно перевод в запрошенном направлении без добавлений и служебного текста.
Не используй другие программы оценки или сравнения с эталонной разметкой."""


def load(root):
    run=json.loads((root/'run.json').read_bytes())
    spec=json.loads((HERE.parent/'translate_events'/'source.json').read_bytes())
    assert run['revision']==spec['revision'] and run['model']==spec['repo']
    assert run['n']==96 and run['batch']==12 and run["transformers"]=="4.57.6"
    assert len(run['batches'])==8 and sum(x['rows'] for x in run['batches'])==96
    expected=rows()
    packet=(HERE/'gpu_input.jsonl').read_bytes()
    assert [json.loads(row) for row in packet.splitlines()]==expected
    assert sha256(packet).hexdigest()==run['data']==DIGEST
    data=[json.loads(s) for s in (root/'outputs.jsonl').read_bytes().splitlines()]
    result={r['id']:r for r in data}
    assert sorted(result)==list(range(96)) and len(data)==96
    for inp in expected:
        out=result[inp['id']]
        assert out['limit']==inp['limit'] and 0<=out['tokens']<=out['limit']
        assert 0<out['prompt']<=run['batches'][out['batch']]['prefix']
    return run,result


def assignments():
    rng=np.random.default_rng(631801)
    order=rng.permutation([r["i"] for r in cases() if r["i"]%16<4]).tolist()
    groups=[[] for _ in range(3)]
    for i,x in enumerate(order):
        groups[i%3].append(2*x)
        groups[(i+1)%3].append(2*x+1)
    assert all(len(set(j//2 for j in g))==8 for g in groups)
    return [rng.permutation(g).tolist() for g in groups]


def content(inputs,outputs,ids):
    parts=[RUBRIC]
    for j,k in enumerate(ids,1):
        parts.append(f"{j}. {inputs[k]['instruction']}\nИсходник. {inputs[k]['input']}\nПеревод. {outputs[k]['text']}")
    return '\n\n'.join(parts)+'\n'


def grades(folder,outputs):
    scores={}
    inputs=rows()
    for i,ids in enumerate(assignments(),1):
        assert (folder/f"{i}.txt").read_text()==content(inputs,outputs,ids)
        raw=(folder/f"r{i}.txt").read_text().strip()
        assert re.fullmatch(r"[01]{3}(?: [01]{3}){7}",raw)
        scores.update(zip(ids,raw.split(),strict=True))
    assert len(scores)==24
    return scores


def pack(root,dest):
    run,outputs=load(root)
    dest.mkdir(exist_ok=True,parents=True)
    inputs=rows()
    for i,ids in enumerate(assignments(),1):
        path=dest/f"{i}.txt"
        body=content(inputs,outputs,ids)
        if path.exists() and path.read_text()!=body:
            raise ValueError("Existing packet differs")
        path.write_text(body)
    print("prepared",sum(map(len,assignments())),"of",run['n'],"editor seconds",run['elapsed_s'])


if __name__=="__main__":
    pack(*map(Path,sys.argv[1:]))
