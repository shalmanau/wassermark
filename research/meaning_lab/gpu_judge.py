"""S91 experimental GPU diagnostics. Frozen likelihoods, no free generation."""
import hashlib
import json
from pathlib import Path
import sys
import time
import math
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from research.qwen.q2 import SOURCES,fetch

MODEL="Qwen3-4B-Instruct-2507"
SPEC=json.loads((Path(__file__).parents[1]/"rewriter4/source.json").read_bytes())

def queries(s,t):
    yield ('same',
           'Сверь правку редактора с исходной фразой. Сохранилась ли в точности вся информация, включая действующих лиц, факты, время, место, степень уверенности, отношение автора и все смысловые оттенки? При добавлении, утрате или двусмысленности ответь 0. Если всё сохранено, ответь 1. Только цифра.\nИсходная фраза: '+s+'\nПравка: '+t)
    yield ('smooth',
           'Оцени русское предложение для публикации. Если оно грамотно, звучит естественно, порядок слов обычен и смысл ясен, ответь 1. Если в нём есть стилистическая неловкость, неестественная инверсия, ошибка в управлении, двусмысленность либо нарушен смысл, ответь 0. Только цифра.\n'+t)


@torch.inference_mode()
def measure(model, tok, rows, out):
    steps=defaultdict(list)
    already={}
    source=[]
    def index(s):
        if s not in already:
            already[s]=len(already)
            steps['base'].append((len(already)-1,tok.encode(s,add_special_tokens=False)))
        return already[s]
    for i,r in enumerate(rows):
        source.append((index(r['s']),index(r['t'])))
        for key,p in queries(r['s'],r['t']):
            a=tok.apply_chat_template([{'role':'user','content':p}],tokenize=True,add_generation_prompt=True)
            steps[key].append((i,a))
    labels=[tok.encode(str(i),add_special_tokens=False)[0] for i in [0,1]]
    assert all(len(tok.encode(str(i),add_special_tokens=False))==1 for i in [0,1])
    print('jobs',[(k,len(v),sum(len(a) for _,a in v)) for k,v in steps.items()],flush=True)
    stats=[]
    start=time.perf_counter()
    totals=0
    fp=out.open('w')
    base={}
    def write(r):
        fp.write(json.dumps(r,allow_nan=False)+'\n')
    for key,jobs in steps.items():
        jobs.sort(key=lambda z:len(z[1]))
        cursor=0
        while cursor<len(jobs):
            k=8 if key=='base' else 24
            block=jobs[cursor:cursor+k]
            assert min(len(a) for _,a in block)>1 and max(len(a) for _,a in block)<1024
            x=tok.pad(dict(input_ids=[a for _,a in block]),padding=True,return_tensors='pt').to('cuda:0')
            mask=x['attention_mask']
            pos=(mask.cumsum(-1)-1).masked_fill(mask==0,0)
            if key=='base':
                # Gather in smaller slices to bound peak allocations.
                z=model.model(**x,position_ids=pos,use_cache=False,return_dict=True).last_hidden_state
                ids=x['input_ids']
                ll=torch.zeros(len(block),device=z.device,dtype=torch.float32)
                for j in range(0,z.shape[1]-1,12):
                    stop=min(z.shape[1]-1,j+12)
                    logits=model.lm_head(z[:,j:stop]).float()
                    vals=torch.log_softmax(logits,dim=-1)
                    ll+=(vals.gather(-1,ids[:,j+1:stop+1].unsqueeze(-1)).squeeze(-1)*mask[:,j:stop]).sum(1)
                    del logits,vals
                for (i,a),score in zip(block,ll.tolist()):
                    base[i]=(round(score,4),len(a))
                del z
            else:
                logits=model(**x,position_ids=pos,use_cache=False,logits_to_keep=1).logits[:,-1].float()
                odds=(logits[:,labels[1]]-logits[:,labels[0]]).tolist()
                for (i,_),value in zip(block,odds):
                    write(dict(i=i,metric=key,value=round(value,5)))
                del logits
            cursor+=len(block)
            totals+=len(block)
            if cursor%240==0 or cursor==len(jobs):
                fp.flush()
                t=time.perf_counter()-start
                stats.append((key,cursor,t))
                print(key,cursor,len(jobs),round(t,1),torch.cuda.max_memory_allocated(),flush=True)
        if key=='base':
            for i,(a,b) in enumerate(source):
                write(dict(i=i,metric='lm',value=base[a]+base[b]))
            fp.flush()
    fp.close()
    return stats


def main():
    t=time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(910097)
    buf=Path(sys.argv[1]).read_bytes()
    assert hashlib.sha256(buf).hexdigest()==sys.argv[2]
    rows=list(map(json.loads,buf.splitlines()))
    SOURCES[MODEL]=SPEC
    path=fetch(Path('/kaggle/temp/models'),MODEL)
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False,padding_side='left')
    model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.float16,device_map='cuda:0',
          local_files_only=True,trust_remote_code=False,use_safetensors=True,attn_implementation='sdpa').eval()
    print('ready',len(rows),round(time.perf_counter()-t,1),flush=True)
    info=measure(model,tok,rows,Path('scores.jsonl'))
    meta=dict(data=sys.argv[2],version=SPEC['revision'],n=len(rows),seconds=time.perf_counter()-t,
              timings=info,gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated())
    Path('judge_run.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':main()
