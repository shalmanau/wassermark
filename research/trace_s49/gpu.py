"""S49. Unmarked conditional traces, including draws outside the visible Fast prefix."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import torch
import transformers

from research.qwen.q2 import SOURCES, fetch
from wassermark.qwen25 import PAD, START, END, MASK, chat_text

K = 64
TEMP = .75
BATCH = 6
LIMIT = 482
MODEL = 'Qwen3-4B-Instruct-2507'
SPEC = json.loads((Path(__file__).parents[1]/'rewriter4/source.json').read_bytes())


def rows(logits):
    """Top raw FP32 scores after the deployment mask, with full-vocab confidence."""
    raw = logits[..., :END+1].float().clone()
    raw[..., START] = -torch.inf
    vals, ids = raw.topk(K)
    lse = torch.logsumexp(raw, dim=-1)
    probs = (vals-lse.unsqueeze(-1)).exp()
    return (ids.int().cpu().numpy(), vals.cpu().numpy(),
            probs.sum(-1).cpu().numpy(), probs[..., 0].cpu().numpy())


def prob(values):
    w = np.exp((values.astype(float)-float(values[0]))/TEMP)
    return w/w.sum()


class Recorder:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.forwards = 0
        self.trace = []

    def step(self, ids, logits, mass, confidence, pos, open_prefix):
        p = prob(logits)
        winner = min(int(np.searchsorted(np.cumsum(p), self.rng.random(), side='right')),len(p)-1)
        token = int(ids[winner])
        self.trace.append((pos, self.forwards, open_prefix, token, mass, confidence, ids, logits))
        return token

    def forward_done(self, device):
        self.forwards += 1

    def draw(self, scores, position, prefix):
        return self.step(*rows(scores), position, all(int(v)<PAD for v in prefix))

    def arrays(self):
        names = ('slot','forward','open','chosen','top_mass','confidence','ids','logits')
        types = (np.int32, np.int32, np.bool_, np.int32, np.float32, np.float32, np.int32, np.float32)
        return {name:np.asarray(items,dtype=dtype)
                for name, items, dtype in zip(names, zip(*self.trace), types, strict=True)}


def finish(out, family, job, tok, initial, generated, rec, limit):
    stem = family+'-'+job['id']
    data = rec.arrays()
    np.savez_compressed(out/(stem+'.npz'),**data)
    text = tok.decode(generated,skip_special_tokens=False).strip()
    if '\ufffd' in text and len(generated)<limit:
        raise ValueError('incomplete encoding')
    return dict(model=family, id=job['id'], file=stem+'.npz', seed=job['seed'],
                prompt_tokens=len(initial), tokens=len(generated), forwards=rec.forwards,
                decisions=len(rec.trace), capped=len(generated)==limit, ids=generated,
                text=text.rstrip('\ufffd'), partial=text.endswith('\ufffd'))


@torch.inference_mode()
def batch_ar(model, prefixes, seeds, device, limit=LIMIT):
    """Left-pad inputs; only cache positions, never next-token IDs, are shared."""
    width = max(map(len,prefixes))
    x = torch.tensor([[PAD]*(width-len(p))+p for p in prefixes], device=device)
    mask = torch.tensor([[0]*(width-len(p))+[1]*len(p) for p in prefixes],device=device)
    positions = (mask.cumsum(-1)-1).masked_fill(mask==0,0)
    recs = [Recorder(seed) for seed in seeds]
    outputs = [[] for _ in prefixes]
    active = [True]*len(recs)
    cache = None
    for pos in range(limit):
        result = model(input_ids=x,attention_mask=mask,position_ids=positions,
                       past_key_values=cache,use_cache=True,logits_to_keep=1)
        cache = result.past_key_values
        data = rows(result.logits[:, -1])
        new = [PAD]*len(recs)
        for i,rec in enumerate(recs):
            if not active[i]:
                continue
            rec.forward_done(device)
            v = rec.step(*(a[i] for a in data), pos, True)
            if v>=PAD:
                active[i] = False
            else:
                outputs[i].append(v)
                new[i] = v
        if not any(active):
            break
        x = torch.tensor(new,device=device).unsqueeze(-1)
        positions = positions[:,-1:]+1
        mask = torch.cat((mask,torch.tensor(active,device=device,dtype=mask.dtype)[:,None]),dim=1)
    return outputs, recs


def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n')


def begin(stage, digest):
    if not torch.cuda.is_available() or transformers.__version__ != '4.57.6':
        raise ValueError('CUDA and pinned transformers required')
    torch.manual_seed(490053)
    torch.set_num_threads(2)
    return dict(experiment='S49', stage=stage, data=digest, k=K, temperature=TEMP,
                devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                torch=torch.__version__, python=platform.python_version(), numpy=np.__version__,
                transformers=transformers.__version__)


def prompts(jobs,tok):
    return [tok.encode(chat_text(j['prompt'], j['system']),add_special_tokens=False).ids for j in jobs]


def ar4(jobs, models, out, meta):
    started = time.perf_counter()
    SOURCES[MODEL] = SPEC
    root = fetch(models,MODEL)
    fetched = time.perf_counter()
    tok = Tokenizer.from_file(str(root/'tokenizer.json'))
    model = transformers.AutoModelForCausalLM.from_pretrained(
        root,local_files_only=True,trust_remote_code=False,use_safetensors=True,
        dtype=torch.float16,attn_implementation='sdpa',device_map='cuda:0').eval()
    device = torch.device('cuda:0')
    meta.update(revision=SPEC['revision'],fetch_s=fetched-started,batch=BATCH,limit=LIMIT)
    q = prompts(jobs,tok)
    # Check masked prefill and cache against separate fixed prefixes, before drawing.
    mixed = q[:BATCH]
    with torch.inference_mode():
        _, checks = batch_ar(model,mixed,[490031]*len(mixed),device,limit=2)
        differences = []
        for i in (0,len(mixed)-1):
            _, solo = batch_ar(model,[mixed[i]],[490031],device,limit=2)
            a,b = checks[i].arrays(),solo[0].arrays()
            differences.append(dict(first_equal=bool(a['ids'][0,0]==b['ids'][0,0]),
                                    top_error=float(abs(a['logits'][0,0]-b['logits'][0,0]))))
        if max(x['top_error'] for x in differences)>1.:
            raise ValueError('unexpected prefill drift')
        meta['padding_check'] = differences
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    measured = time.perf_counter()
    meta.update(load_warm_s=measured-fetched,batches=[])
    with (out/'answers.jsonl').open('w') as stream:
        for i in range(0,len(jobs),BATCH):
            group = jobs[i:i+BATCH]
            init = q[i:i+BATCH]
            t = time.perf_counter()
            ids, recs = batch_ar(model,init,[j['seed'] for j in group],device)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-t
            for j,initial,row,rec in zip(group,init,ids,recs,strict=True):
                item = finish(out,'ar4',j,tok,initial,row,rec,LIMIT)
                print(json.dumps(item,ensure_ascii=False),file=stream,flush=True)
            meta['batches'].append(dict(start=i,seconds=elapsed,tokens=sum(map(len,ids))))
            print(i, 'of',len(jobs), round(elapsed,2),flush=True)
    meta.update(peak=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
                run_including_save_s=time.perf_counter()-measured)


def paired(jobs, models, out, meta):
    from research.grounded_prose import generate as driver
    jobs=[j for j in jobs if j['lang']=='en' and j['style']=='existing']
    for j in jobs:
        j['arm']=j['channel']='plain'
    driver.ARMS=('plain',)
    def collect(net,r,prompt,classes,limit,temp):
        rec = Recorder(r['seed'])
        start = time.perf_counter()
        fn = driver.r2s.base.ar if net.family=='ar' else driver.r2s.base.fast
        generated = fn(net,prompt,rec,limit)
        driver.r2s.base.sync(net.device)
        elapsed = time.perf_counter()-start
        if 'id' not in r:
            return {}  # Discard the driver's 8-step warmup.
        result = finish(out,net.family,r,net.tokenizer,prompt,generated,rec,limit)
        result['seconds_including_trace']=elapsed
        return result
    driver.sample=collect
    driver.evaluate(jobs,models,out,digest_data=meta['data'],limit=320,temp=TEMP,experiment='S49-paired')


def run(inp,models,out,digest,stage):
    if hashlib.sha256(inp.read_bytes()).hexdigest()!=digest:
        raise ValueError('invalid workload')
    jobs=list(map(json.loads,inp.read_bytes().splitlines()))
    if len(jobs)!=48 or len({j['id'] for j in jobs})!=48:
        raise ValueError('bad job packet')
    out.mkdir(parents=True,exist_ok=True)
    meta = begin(stage,digest)
    if stage=='ar4':
        ar4(jobs,models,out,meta)
        save(out/'run.json',meta)
    elif stage=='paired':
        paired(jobs,models,out,meta)
    else:
        raise ValueError(stage)
    print('done',stage,flush=True)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:4]),*sys.argv[4:])
