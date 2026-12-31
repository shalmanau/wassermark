"""One private CPU run per article. The local language model never sees the message."""
from pathlib import Path
import json
import re
import sys
import time
import hashlib
from dataclasses import asdict

from research.meaning_target.pack import inputs
from wassermark.meaning_syntax import _load
from wassermark.meaning_text import Edit,SEED,estimate,words
from wassermark.live_ar import SOURCES
from research.meaning_teacher.evaluate import send

RULES="""Ты литературный редактор. Сохрани в данном тексте все слова, кроме пронумерованных фрагментов в скобках. Для каждого дай только подходящую по смыслу, стилю и грамматике замену. Напиши ТОЛЬКО замену в правильном падеже и времени. Сохрани все детали и оттенки. Если нет точного естественного синонима, укажи прочерк. Не повторяй исходный фрагмент. Разрешено два варианта через вертикальную черту.
Пример
Ветер [1: усилился] к вечеру. [2: Вскоре] мы зашли в [3: лодку].
1. стал сильнее
2. В скором времени
3. -
Текст для редактуры
"""


def slices(text,parser):
    order={'VERB':0,'AUX':1,'ADV':1,'SCONJ':2,'ADP':2,'ADJ':3,'NOUN':4}
    pairs=[]
    for p,a,b,s,tag in inputs(text,parser):
        size=len(words(s[a:b]))
        cost=order[tag]+(.6 if size==1 else abs(size-2)*.1)
        if tag in ('NOUN','ADJ') and size>1:cost-=1
        pairs.append((cost,p+a,p+b))
    slots=[]
    for cost,a,b in sorted(pairs):
        if any(c<b and a<d for c,d in slots):continue
        slots.append((a,b))
        if len(slots)==42:break
    return sorted(slots)


def propose(text,parser,llm):
    from llama_cpp import LlamaGrammar
    slots=slices(text,parser)
    if not slots:return [],''
    chunks=[]
    last=0
    for i,(a,b) in enumerate(slots,1):
        chunks.extend([text[last:a],f'[{i}: {text[a:b]}]'])
        last=b
    chunks.append(text[last:])
    source=''.join(chunks).replace('<|','< |').replace('|>','| >')
    prompt='<|im_start|>user\n'+RULES+source+'<|im_end|>\n<|im_start|>assistant\n'
    rules='root ::= '+' '.join(f'"{i}. " result "\\n"' for i in range(1,len(slots)+1))
    rules+='\nresult ::= "-" | phrase (" | " phrase)?\nphrase ::= word (" " word){0,4}\nword ::= [А-ЯЁа-яё] [а-яё-]{0,20}'
    grammar=LlamaGrammar.from_string(rules,verbose=False)
    q=llm.create_completion(prompt=prompt,temperature=.2,repeat_penalty=1.05,seed=7955,
                            max_tokens=660,grammar=grammar)
    raw=q['choices'][0]['text']
    bank=[]
    for i,line in enumerate(raw.split('\n')[:-1],1):
        if not line.startswith(f'{i}. '):raise ValueError('inconsistent structure')
        a,b=slots[i-1]
        for proposed in line.partition('. ')[-1].split(' | '):
            if (proposed=='-' or words(proposed)==words(text[a:b]) or
                    proposed[0].isupper()!=text[a].isupper()):continue
            bank.append(Edit(a,b,proposed,1,'model'))
    return bank,raw


def main(w,stop):
    from llama_cpp import Llama
    start=time.monotonic()
    path=w.parent/'qwen'/SOURCES['ar4'][2]
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SOURCES['ar4'][3]:raise ValueError('wrong model')
    llm=Llama(model_path=str(path),n_ctx=3000,n_threads=2,n_batch=256,n_threads_batch=2,n_gpu_layers=0,verbose=False)
    parser=_load('ru',w/'runtime'/'parser')
    print('loaded',time.monotonic()-start,flush=True)
    stats=[]
    for doc in json.loads((w/'dev.json').read_text())[:stop]:
        text=doc['text']
        name=doc['id']
        out=w/'local135'/(name+'.json')
        out.parent.mkdir(exist_ok=True)
        if out.exists():
            stats.append(json.loads(out.read_text())['metrics'])
            continue
        t=time.monotonic()
        bank,raw=propose(text,parser,llm)
        transform=time.monotonic()-t
        packet=send(text,bank,'h',SEED)
        metrics=dict(id=name,words=len(words(text)),choices=len(bank),bound=round(estimate(text,bank),3),
                     seconds=round(transform,3),success=bool(packet),used=len(packet.edits) if packet else 0)
        record=dict(metrics=metrics,raw=raw,bank=[asdict(e) for e in bank],output=asdict(packet) if packet else None)
        out.write_text(json.dumps(record,ensure_ascii=False))
        stats.append(metrics)
        print(metrics,flush=True)
        (Path(__file__).parent/'result.json').write_text(json.dumps(stats,indent=2)+'\n')


if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
