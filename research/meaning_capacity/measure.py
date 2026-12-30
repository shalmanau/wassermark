"""T4 adapter for measuring editorial coverage. No endpoint and no private prose."""
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from dataclasses import asdict
from hashlib import file_digest,sha256
from pathlib import Path
import json
import multiprocessing
import os
import time
from urllib.request import urlopen

from wassermark.meaning_editor import Editor,allowed
from wassermark.meaning_syntax import _MODELS

ASSETS=Path('/kaggle/temp/inference')
ROOT=Path(__file__).parents[2]
SPECS=json.loads((Path(__file__).parent/'models.json').read_text())
REV='17d6bbfb7f138f9ba2cf04692f15d892becf0246'
MODEL=None


def check(path,expected):
    with path.open('rb') as f:
        assert file_digest(f,'sha256').hexdigest()==expected[0] and path.stat().st_size==expected[1]


def ud(name,digest):
    parser=ASSETS/'parser'
    parser.mkdir(exist_ok=True,parents=True)
    path=parser/name
    url=f'https://raw.githubusercontent.com/jwijffels/udpipe.models.ud.2.5/{REV}/inst/udpipe-ud-2.5-191206/{path.stem}-ud-2.5-191206.udpipe'
    for i in range(3):
        try:
            with urlopen(url,timeout=80) as stream:
                binary=stream.read()
            if sha256(binary).hexdigest()!=digest:raise ValueError('digest')
            path.write_bytes(binary)
            return
        except (OSError,ValueError) as e:
            print(type(e).__name__,i,flush=True)
    raise RuntimeError('No verified model')


def prepare():
    from research.meaning_gate.run import fetch
    rank=next(Path('/kaggle/input').rglob('rank.safetensors'))
    check(rank,SPECS['rank'])
    check(ROOT/'graph.json',SPECS['graph'])
    ASSETS.mkdir(exist_ok=True,parents=True)
    (ASSETS/'rank.safetensors').write_bytes(rank.read_bytes())
    print('rank checked',flush=True)
    with ThreadPoolExecutor(4) as pool:
        futures=[pool.submit(ud,*v) for v in _MODELS.values()]
        futures.extend(pool.submit(fetch,SPECS[k],ASSETS/k) for k in ('rut5','tiny2'))
        for f in futures:f.result()


def cpu():
    import torch
    from wassermark.meaning_models import Models,Ranker,Graph,tokenizer
    # CPU workers collect the short list. Only the owner process needs a GPU.
    class FirstPass(Models):
        def __init__(self):
            torch.set_num_threads(1)
            self.graph=Graph(ROOT/'graph.json')
            self.ranker=Ranker(ASSETS/'tiny2')
            self.ranker.restore(ASSETS/'rank.safetensors')
            self.ranker.eval()
            self.tok=tokenizer(ASSETS/'tiny2')
            self.transfer=None
            self.queue=[]

        def conditional(self,edits,deadline):
            self.queue=edits
    global MODEL
    MODEL=Editor(ASSETS,threads=1)
    MODEL.models=FirstPass()


def proposals(row):
    t=time.monotonic()
    text=row['text']
    assert sha256(text.encode()).hexdigest()==row['sha256']
    fast=list(MODEL.fast_edits(text,t+180))
    MODEL.models.queue=[]
    MODEL.inspect(text,deadline=t+180,include_grammar=False,practical=True)
    return row['id'],fast,MODEL.models.queue,round(time.monotonic()-t,3)


def score(tok,net,queue):
    import torch
    from torch.nn import functional as F
    pairs={}
    tokens={}
    def add(s):
        if s not in tokens:tokens[s]=tok.encode(s)+[tok.eos_id()]
    for r in queue:
        add(r.s)
        add(r.t)
        for q in ((r.s,r.s),(r.s,r.t),(r.t,r.s)):pairs[q]=None

    def pack(items,pad):
        mx=max(len(s) for s in items)
        return torch.tensor([s+[pad]*(mx-len(s)) for s in items],device=net.device)

    items=sorted(pairs,key=lambda p:max(len(tokens[k]) for k in p))
    for k in range(0,len(items),16):
        block=items[k:k+16]
        x=pack([tokens[s] for s,_ in block],net.config.pad_token_id)
        y=pack([tokens[t] for _,t in block],-100)
        preds=net(input_ids=x,attention_mask=x.ne(net.config.pad_token_id).long(),
                  labels=y,use_cache=False).logits
        per=F.cross_entropy(preds.float().flatten(0,1),y.flatten(),reduction='none').view(y.shape)
        for item,val in zip(block,(-per.sum(-1)).tolist(),strict=True):
            pairs[item]=val
    for r in queue:
        orig=pairs[r.s,r.s]
        r.direct=pairs[r.s,r.t]-orig
        r.reverse=pairs[r.t,r.s]-orig
    return len(items)


def main():
    start=time.monotonic()
    prepare()
    import torch
    from transformers import AutoModelForSeq2SeqLM
    from sentencepiece import SentencePieceProcessor
    rows=json.loads((ROOT/'articles.json').read_text())
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    model=AutoModelForSeq2SeqLM.from_pretrained(ASSETS/'rut5',local_files_only=True,
              trust_remote_code=False,use_safetensors=True,dtype=torch.float32).eval().to('cuda')
    tok=SentencePieceProcessor(model_file=str(ASSETS/'rut5/spiece.model'))
    print('ready',len(rows),torch.cuda.get_device_name(),round(time.monotonic()-start,1),flush=True)
    throughput=[]
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn'),
                             initializer=cpu) as pool,torch.inference_mode(),Path('bank.jsonl').open('w') as stream:
        for i,(name,fast,queue,seconds) in enumerate(pool.map(proposals,rows)):
            gpu=time.monotonic()
            jobs=score(tok,model,queue)
            gpu=round(time.monotonic()-gpu,3)
            good=[ed for r in queue if (ed:=allowed(r)) is not None]
            metrics=dict(id=name,fast=len(fast),queue=len(queue),kept=len(good),
                         jobs=jobs,syntax_seconds=seconds,gpu_seconds=gpu)
            throughput.append(metrics)
            print(json.dumps(dict(**metrics,edits=[asdict(x) for x in fast+good]),
                             allow_nan=False,ensure_ascii=False),file=stream,flush=True)
            if i%10==0 or i+1==len(rows):
                print('jobs',i+1,name,len(fast),len(good),round(time.monotonic()-start,2),flush=True)
    Path('timing.json').write_text(json.dumps(dict(seconds=round(time.monotonic()-start,3),
            peak_bytes=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name(),data=throughput),indent=2))


if __name__=='__main__':main()
