"""Integrity checks and 36 prespecified independent quality checks before decoding."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import sys
from .tasks import HERE,rows,INSTR,cases

DIGEST="36f4b34425679bb0621acb0d9b6da180a413eca3144b73694f455f385a52349c"
AUDIT=tuple(int(i) for i in np.random.default_rng(634211).permutation(
    [k*len(INSTR)+j for k,c in enumerate(cases()) if c['i']%16<2 and not c['wide']
     for j in range(len(INSTR))]))


def load(root):
    run=json.loads((root/'run.json').read_bytes())
    spec=json.loads((HERE.parent/'rewriter4'/'source.json').read_bytes())
    assert run['revision']==spec['revision'] and run['model']==spec['repo']
    assert run['n']==432 and run['batch']==12 and run["transformers"]=="4.57.6"
    assert len(run['batches'])==36 and sum(x['rows'] for x in run['batches'])==432
    expected=rows()
    packet=(HERE/'gpu_input.jsonl').read_bytes()
    assert [json.loads(row) for row in packet.splitlines()]==expected
    assert sha256(packet).hexdigest()==run['data']==DIGEST
    data=[json.loads(s) for s in (root/'outputs.jsonl').read_bytes().splitlines()]
    result={r['id']:r for r in data}
    assert sorted(result)==list(range(432)) and len(data)==432
    for inp in expected:
        out=result[inp['id']]
        assert out['limit']==inp['limit'] and 0<=out['tokens']<=out['limit']
        assert 0<out['prompt']<=run['batches'][out['batch']]['prefix']
    return run,result


def grades(directory):
    values={}
    for i in range(4):
        words=(directory/f"r{i+1}.txt").read_text().split()
        assert len(words)==9
        for w,j in zip(words,AUDIT[9*i:9*i+9],strict=True):
            assert len(w)==3 and set(w)<={"0","1"}
            values[j]=w
    return values


def pack(root,dest):
    run,result=load(root)
    dest.mkdir(exist_ok=True,parents=True)
    inputs=rows()
    rubric=("Проверь девять пар по порядку. В rN.txt запиши одну строку с девятью группами по три "
            "двоичные цифры через пробел. Каждая оценка независима от остальных. "
            "Первая — объяснение физически верно, сохранены причинная связь, верные полушария "
            "и все примеры. При сжатии достаточно основного объяснения, примеры не нужны. "
            "Учитывай обычные варианты написания и транслитерации. "
            "Вторая — естественный законченный текст без существенных языковых ошибок. "
            "Третья — точное выполнение требуемой операции на нужном языке, без добавлений "
            "и служебного текста. Для пересказа недостаточно копирования или пунктуационных правок. "
            "При сжатии проверь предел в 35 слов, считая по пробелам.")
    for i in range(4):
        parts=[rubric]
        for j,k in enumerate(AUDIT[9*i:9*i+9],1):
            task=inputs[k]
            parts.append(f"{j}. {task['instruction']}\nИсходник. {task['input']}\nРезультат. {result[k]['text']}")
        (dest/f"{i+1}.txt").write_text("\n\n".join(parts)+"\n")
    print("prepared",len(AUDIT),"of",run['n'],"editor seconds",run['elapsed_s'])


if __name__=="__main__":
    pack(*map(Path,sys.argv[1:]))
