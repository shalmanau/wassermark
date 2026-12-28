"""D5c. Conditioned Fast answers and tentative addresses for missing context."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import softmax
import torch

from research.fast_quality.cool import reveal, base, T
from wassermark.local_race import LocalRace
from wassermark.projected_race import compete, weighted_choice
from wassermark.projector import QwenProjector
from wassermark.qwen25 import MASK, END, PAD, START, Qwen25, chat_text
from wassermark.walsh_local import LocalClasses, WalshLocal, cell

FROZEN = 'd061fcfe8f850fe71e7f466d8b7f619ef7405fee0d97a3b9a3204c9366c5132d'
ARMS = ('plain','local','draft','local8')
KEYS = (3313,3323,3343)
LIMIT = 240
MODEL = 'Fast_dLLM_v2_1.5B'
SYSTEM = ('Write one natural English paragraph of 90 to 120 words for a science student. '
          'State the supplied answer in a complete first sentence. Explain it with two relevant '
          'facts from the passage. Use only information explicitly supported by the passage. '
          'Keep its conditions and qualifications. Use your own words. Give no heading or list. '
          'Do not repeat yourself or mention the passage. End with a complete sentence.')


def prompts(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=FROZEN:
        raise ValueError('Different D5c pilot')
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    if len(rows)!=6 or len({r['source'] for r in rows})!=6:
        raise ValueError('Different D5c trial count')
    return rows


def instruction(tok,row):
    user='Question: '+row['prompt']+'\nAnswer: '+row['answer']+'\nPassage: '+row['support']
    return tok.encode(chat_text(user,SYSTEM),add_special_tokens=False).ids


def payload(i):
    return int(np.random.default_rng([55697,i]).integers(256))


def fill(prefix, guesses, k):
    """Replace only still-hidden IDs, using this same subblock's stale predictions."""
    if any(v>=PAD and v!=MASK for v in prefix):
        return None
    if MASK not in prefix:
        return prefix
    result = list(prefix)
    offset = k-len(prefix)
    for i,token in enumerate(prefix):
        if token==MASK:
            j = offset+i
            if j<0 or j>=k:
                return None
            value = int(guesses[j])
            if not 0<=value<PAD:
                return None
            result[i] = value
    return result


class Field(LocalRace):
    def __init__(self,tok,key,message):
        super().__init__(tok,key)
        self.writer = (WalshLocal(LocalClasses(tok),key,bits=8,message=message)
                       if message is not None else None)

    def uniform(self,address,token_id):
        if self.writer is not None:
            return self.writer.uniform(cell(address,token_id),0)
        return super().uniform(address,token_id)


class Sampler:
    def __init__(self,tok,i,arm):
        if arm not in ARMS or not 0<=i<6:
            raise ValueError('Undeclared D5c profile')
        self.key = KEYS[i%3]
        self.seed = 58600+i
        self.arm = arm
        self.payload = payload(i) if arm=='local8' else None
        self.reader = Field(tok,np.random.default_rng([8,self.key]).bytes(32),self.payload)
        self.project = QwenProjector(self.reader)
        self.rng = np.random.default_rng(self.seed)
        self.guesses, self.offset = None, None
        self.seconds = self.entropy = self.hidden_entropy = 0.
        self.boundary = self.grouped = self.missing = self.decisions = 0
        self.filled = self.busy = 0
        self.raced, self.tentative, self.used = {}, {}, set()

    def preview(self,guesses,k):
        self.guesses,self.offset = guesses,k

    def draw(self,scores,prefix,*,grouped):
        started = time.perf_counter()
        values = scores[:END+1].float().clone()
        values[START] = -torch.inf
        logits,ids = (values/T).topk(base.TOP)
        tokens = ids.tolist()
        prob = softmax(logits.cpu().numpy().astype(float))
        if not np.isfinite(prob).all():
            raise ValueError('Non-finite D5c probability')
        entropy = -float(prob @ np.log(np.maximum(prob,1.e-300)))
        unknown = any(t>=PAD for t in prefix)
        self.grouped += int(grouped)
        self.missing += int(unknown)
        self.decisions += 1
        self.entropy += entropy
        self.hidden_entropy += entropy if unknown else 0.
        proposed = None if unknown else prefix
        if self.arm=='draft' and unknown:
            proposed=fill(prefix,self.guesses,self.offset)
            self.filled += int(proposed is not None)
        if self.arm=='plain' or proposed is None:
            idx=weighted_choice(prob,self.rng)
        else:
            address,codes=self.project(proposed,tokens)
            self.busy += int(not unknown and address in self.tentative)
            idx,winner=compete(prob,codes,address,None,self.reader,self.used,self.rng)
            if winner is not None:
                if address in self.raced:
                    raise ValueError('Repeated race')
                self.raced[address]=winner
                if unknown:
                    self.tentative[address]=winner
        self.seconds+=time.perf_counter()-started
        return tokens[idx]


def generate(net,q,arm,i,*,limit=LIMIT):
    writer=Sampler(net.tokenizer,i,arm)
    initial=instruction(net.tokenizer,q)
    base.sync(net.device)
    started=time.perf_counter()
    ids,calls=reveal(net,initial,writer,limit)
    base.sync(net.device)
    elapsed=time.perf_counter()-started
    raw=net.tokenizer.decode(ids).strip()
    text=raw.rstrip('\ufffd')
    actual=writer.reader.ids(text)
    if '\ufffd' in text or (raw!=text and len(ids)<limit):
        raise ValueError('Encoding failure')
    if not len(ids)<=writer.decisions+writer.boundary or len(ids)>limit or net.family!='fast':
        raise ValueError('Invalid visible trajectory')
    return dict(model=net.family,source=q['source'],arm=arm,key=writer.key,seed=writer.seed,
                seconds=elapsed,sampler=writer.seconds,forwards=calls,decisions=writer.decisions,
                unavailable=writer.missing, fixed_boundary=writer.boundary,grouped=writer.grouped,
                raw_entropy=writer.entropy,hidden_entropy=writer.hidden_entropy,raced=len(writer.raced),
                aligned=writer.reader.matches(actual,writer.raced),units=len(actual),
                filled=writer.filled,tentative=len(writer.tentative),busy=writer.busy,
                draft_matches=writer.reader.matches(actual,writer.tentative),
                prompt_tokens=len(initial),tokens=len(ids),capped=len(ids)==limit,
                incomplete_utf8=raw!=text,ids=ids,text=text,bits=8 if arm=='local8' else 0,
                payload=writer.payload)


def save(path,data):
    pending=path.with_suffix('.partial')
    pending.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    pending.replace(path)


def run(data,models,out):
    import transformers
    from research.qwen.q2 import fetch
    if not torch.cuda.is_available() or transformers.__version__!='4.57.6':
        raise RuntimeError('Expected the pinned T4 environment')
    questions=prompts(data)
    out.mkdir(exist_ok=True,parents=True)
    metadata=dict(data=FROZEN,model=MODEL,gpu=torch.cuda.get_device_name(0),
                  torch=torch.__version__,transformers=transformers.__version__,system=SYSTEM,
                  keys=KEYS,arms=ARMS,temp=T,threshold=base.THRESHOLD,top=base.TOP,
                  subblock=base.SUBBLOCK,limit=LIMIT,n=0)
    save(out/'run.json',metadata)
    torch.manual_seed(58600)
    start=time.perf_counter()
    net=Qwen25.load(fetch(models,MODEL),device='cuda')
    metadata['loaded_s']=time.perf_counter()-start
    metadata['prompt_lengths']=[len(instruction(net.tokenizer,r)) for r in questions]
    for arm in ARMS:
        tech=dict(base.WARMUP,answer='heat')
        json.dumps(generate(net,tech,arm,0,limit=8),allow_nan=False)
    metadata['ready_s']=time.perf_counter()-start
    torch.cuda.reset_peak_memory_stats()
    with (out/'fast.jsonl').open('x') as stream:
        for i,q in enumerate(questions):
            for arm in np.random.default_rng([55691,i]).permutation(ARMS).tolist():
                record=generate(net,q,arm,i)
                stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
                stream.flush()
                metadata['n']+=1
                metadata.update(peak=torch.cuda.max_memory_allocated(),elapsed_s=time.perf_counter()-start)
                save(out/'run.json',metadata)
                print('D5c',metadata['n'],'of 24',round(metadata['elapsed_s'],1),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','models','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
