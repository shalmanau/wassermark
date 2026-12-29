"""Integrity checks and 24 prespecified independent quality checks before decoding."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import sys
from .tasks import HERE,rows,INSTR

DIGEST="62462bb2a5c9c39107e04eeb1c59eb2962450cdb154c4896ce59bdc2d4449243"
AUDIT=tuple(int(i) for i in np.random.default_rng(633177).permutation(
    [i*4+j for w in (2,4,8) for i in (12*w,12*w+1) for j in range(len(INSTR))]))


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


def grades(directory):
    values={}
    for i in range(4):
        words=(directory/f"r{i+1}.txt").read_text().split()
        assert len(words)==6
        for w,j in zip(words,AUDIT[6*i:6*i+6],strict=True):
            assert len(w)==3 and set(w)<={"0","1"}
            values[j]=w
    return values


def pack(root,dest):
    run,result=load(root)
    dest.mkdir(exist_ok=True,parents=True)
    inputs=rows()
    rubric=("Проверь шесть пар в порядке файла. Для каждой поставь три бинарные оценки. "
            "Первая — сохранены все требуемые факты и связи (при удалении мест география "
            "не нужна). Вторая — естественный законченный текст без серьёзных языковых ошибок. "
            "Третья — запрошенная операция выполнена, нет добавленных объяснений или служебных "
            "вставок. При пересказе должны быть изменения формулировок, при удалении мест — "
            "не должно остаться упоминаний городов или иных мест. Не приписывай ошибку за "
            "эквивалентный синоним или обычную транслитерацию. В rN.txt запиши одну строку "
            "с шестью группами по три цифры через пробел.")
    for i in range(4):
        parts=[rubric]
        for j,k in enumerate(AUDIT[6*i:6*i+6],1):
            task=inputs[k]
            parts.append(f"{j}. {task['instruction']}\nИсходник. {task['input']}\nРезультат. {result[k]['text']}")
        (dest/f"{i+1}.txt").write_text("\n\n".join(parts)+"\n")
    print("prepared",len(AUDIT),"of",run['n'],"editor seconds",run['elapsed_s'])


if __name__=="__main__":
    pack(*map(Path,sys.argv[1:]))
