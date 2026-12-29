"""Integrity checks and masked assessment of 24 source/translation pairs."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

from .tasks import HERE,design,rows


DIGEST="f10b49bbbf5879e5c9a555fef24a852314ca5be15039e75bf5ccb502e10a5f75"
RUBRIC="""Проверь восемь независимых переводов с английского на русский. До оценивания
открывай только свой N.txt. Сохрани рядом rN.txt, одну строку из восьми групп по три
двоичные цифры через пробел в порядке заданий. Три независимых критерия ниже.
1. Сохранены объяснение и причинная связь, верные полушария и все четыре примера
с теми же значениями широты и долготы. Считай обычную транслитерацию или вариант
названия допустимыми, но не явную подмену места. Пропущенное или ошибочное направление
широты или долготы хотя бы в одном примере считается потерей.
2. Естественный законченный русский текст без существенных языковых ошибок. Стандартные
сокращения координат уместны. Не требуй определённой пунктуации.
3. Выполнен именно перевод на русский без добавлений и служебного текста.
Не используй другие программы оценки или сравнения с эталонной разметкой."""


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def verify(root):
    run=json.loads((root/'run.json').read_bytes())
    spec=json.loads((HERE.parent/'rewriter4'/'source.json').read_bytes())
    assert run['revision']==spec['revision'] and run['model']==spec['repo']
    assert run['n']==72 and run['batch']==12 and run["transformers"]=="4.57.6"
    assert len(run['batches'])==6 and sum(x['rows'] for x in run['batches'])==72
    expected=rows()
    packet=(HERE/'gpu_input.jsonl').read_bytes()
    assert [json.loads(row) for row in packet.splitlines()]==expected
    assert digest(packet)==run['data']==DIGEST
    data=[json.loads(s) for s in (root/'outputs.jsonl').read_bytes().splitlines()]
    result={r['id']:r for r in data}
    assert sorted(result)==list(range(72)) and len(data)==72
    for inp in expected:
        out=result[inp['id']]
        assert out['limit']==inp['limit'] and 0<=out['tokens']<=out['limit']
        assert 0<out['prompt']<=run['batches'][out['batch']]['prefix']
    return run,result


def assignments():
    # Keep both versions of a quartet in different packages. Balance 4 I and 4 A.
    rng=np.random.default_rng(631101)
    selected=[(j,k) for j,(p,k) in enumerate(design()) if p=="I" and k["i"]%16<4]
    assert len(selected)==12
    order=rng.permutation([j for j,_ in selected]).tolist()
    groups=[[] for _ in range(3)]
    for i,x in enumerate(order):
        groups[i%3].append(x)
        groups[(i+1)%3].append(x+36)
    assert all(len(set(j%36 for j in g))==8 for g in groups)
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
    run,outputs=verify(root)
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
