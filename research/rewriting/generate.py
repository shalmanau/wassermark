"""Generate deterministic sentence paraphrases, translations, and round trips.

The generator never receives a watermark, seed, detector, encoder log, label
or reference answer. Only exact duplicates are cached between documents.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import time

from wassermark.encoders import Translator, batches

BOUNDARY = re.compile(r'(?<=[.!?…])\s+(?=[А-ЯЁA-Z0-9«“"])')
CHECK = ('Water can form ice in cold winter weather.',
         'The afternoon sky is blue because the air scatters sunlight.',
         'A lens makes light rays change direction as they pass through the glass.')
RU_CHECK = ('Молекулы воздуха рассеивают свет в разные стороны.',
            'В холодную погоду вода в неглубоком пруду может замёрзнуть.',
            'При отдалении от магнита магнитное поле слабеет.')


def split(text):
    return [s for s in BOUNDARY.split(text.strip()) if s]


def docs(folder, lang):
    if lang == 'ru':
        data = folder/'s7-texts'
        report = json.loads((Path(__file__).parents[1]/'word_payload'/'pilot.json').read_bytes())
        for row in report['results']:
            for example in row['s7']['examples']:
                name = f"{row['alpha']}-{row['seed']}-{example['bits']}-{example['value']}"
                text = (data/f'{name}.txt').read_text().strip()
                if hashlib.sha256(text.encode()).hexdigest() != example['text_sha256']:
                    raise ValueError('input changed')
                yield name, text
    elif lang=='en':
        for model in ('ar','fast'):
            seen = {}
            for root in ('paired-prose-v2/paired','paired-clock-v1/clock'):
                answers = folder/root/(model+'.jsonl')
                for row in map(json.loads, answers.read_text().splitlines()):
                    name = f"{model}-{row['arm']}-{row['source'].split('/')[-1]}"
                    if name in seen:
                        assert row['arm'] == 'plain' and seen[name] == row['text']
                        continue
                    seen[name] = row['text']
                    yield name, row['text']
            if len(seen)!=96:
                raise ValueError('incomplete paired inputs')
    else:
        raise ValueError('language should be en or ru')


class Paraphraser:
    def __init__(self, path, lang):
        from transformers import T5ForConditionalGeneration, T5Tokenizer
        self.tok = T5Tokenizer.from_pretrained(path, local_files_only=True, legacy=True)
        self.model = T5ForConditionalGeneration.from_pretrained(
            path, local_files_only=True, use_safetensors=True).eval()
        self.lang = lang

    def transform(self, texts):
        import torch
        x = [('paraphrase: ' if self.lang == 'en' else '')+s for s in texts]
        batch = self.tok(x, padding=True, truncation=False, return_tensors='pt')
        if batch.input_ids.shape[1]>512:
            raise ValueError('input too long')
        with torch.inference_mode():
            output = self.model.generate(
                **batch, do_sample=False, num_beams=3, encoder_no_repeat_ngram_size=6,
                max_new_tokens=96)
        return self.tok.batch_decode(output,skip_special_tokens=True)


def check_model(models,lang):
    name = 'paws-t5' if lang == 'en' else 'ru-t5'
    m = Paraphraser(models/name,lang)
    for result in m.transform(CHECK if lang=='en' else RU_CHECK):
        if not result.strip():
            raise ValueError('empty smoke response')
        print(result, flush=True)


def transform(folder,models,lang,out):
    import torch
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True,parents=True)
    inputs=dict(docs(folder,lang))
    items={key:split(s) for key,s in inputs.items()}
    text=list(dict.fromkeys(t for doc in items.values() for t in doc))
    print(lang,len(inputs),'answers',sum(map(len,items.values())),'sentences',
          len(text),'different',flush=True)
    meta=dict(lang=lang, documents=len(inputs),sentences=sum(map(len,items.values())),
              distinct=len(text),library={m:version(m) for m in ['torch','transformers','sentencepiece']})
    table={}
    kinds=('para','forward','roundtrip')
    for kind in kinds:
        t=time.perf_counter()
        if kind=='para':
            name='paws-t5' if lang=='en' else 'ru-t5'
            sys = Paraphraser(models/name,lang)
            f=sys.transform
        else:
            to_ru=(lang=='en')==(kind=='forward')
            sys=Translator(models/('en-ru' if to_ru else 'ru-en'))
            f=sys.translate
        path=out/(kind+'.jsonl')
        cache={}
        if path.is_file():
            for line in path.read_text().splitlines():
                entry=json.loads(line)
                cache[entry['s']]=entry['t']
        lookup=table['forward'] if kind=='roundtrip' else {s:s for s in text}
        missing=list(dict.fromkeys(s for s in lookup.values() if s not in cache))
        print(kind,'pending',len(missing),flush=True)
        with path.open('a') as file:
            for j,(_,batch) in enumerate(batches(missing,8 if kind=='para' else 16)):
                outputs=f(batch)
                for s,tgt in zip(batch,outputs,strict=True):
                    file.write(json.dumps({'s':s,'t':tgt},ensure_ascii=False)+'\n')
                    cache[s]=tgt
                file.flush()
                if j%10==0:
                    print(kind,len(cache),round(time.perf_counter()-t,1),flush=True)
        table[kind]={s:cache[lookup[s]] for s in text}
        meta[kind]=dict(processed=len(missing),elapsed=time.perf_counter()-t,
                        empty=sum(not s.strip() for s in table[kind].values()))
        del sys,f
        gc.collect()
    rows=[]
    for name,sent in items.items():
        changes={k:[mapping[t] for t in sent] for k,mapping in table.items()}
        changed=list(sent)
        if sent:
            i=len(sent)//2
            changed[i]=changes['para'][i]
        rows.append(dict(name=name,original=inputs[name],sentences=sent,middle=changed,**changes))
    (out/'results.json').write_text(json.dumps(rows,ensure_ascii=False)+'\n')
    (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('lang',choices=['en','ru'])
    p.add_argument('models',type=Path)
    p.add_argument('folder',type=Path,nargs='?')
    p.add_argument('out',type=Path,nargs='?')
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    if args.check:
        check_model(args.models,args.lang)
    else:
        transform(args.folder,args.models,args.lang,args.out)
