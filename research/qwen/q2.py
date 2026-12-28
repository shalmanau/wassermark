"""Generate paired Qwen2.5 and Fast-dLLM v2 answers with identical SciQ inputs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
from pathlib import Path
import platform
import resource
import time

import requests
import torch
import transformers

from research.qwen.prepare import SYSTEM
from research.qwen.check import metrics
from wassermark.qwen25 import SOURCES, Qwen25, digest


def fetch(root,name):
    spec=SOURCES[name]
    folder=root/name
    folder.mkdir(parents=True,exist_ok=True)
    def get(f):
        local=folder/f
        if local.is_file() and digest(local)==spec['files'][f]:
            return
        url=f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{f}"
        tmp=folder/(f+'.partial')
        for trial in range(4):
            try:
                with requests.get(url,timeout=(30,180),stream=True) as resp:
                    if not resp.ok:
                        raise ValueError(f'HTTP {resp.status_code}')
                    h=hashlib.sha256()
                    with tmp.open('wb') as fp:
                        for chunk in resp.iter_content(2**20):
                            h.update(chunk)
                            fp.write(chunk)
                    if h.hexdigest()!=spec['files'][f]:
                        raise ValueError('checksum mismatch')
                    tmp.replace(local)
                print(name,f,'checked',flush=True)
                return
            except (ValueError,requests.RequestException) as exc:
                print(name,f,'attempt',trial+1,type(exc).__name__,flush=True)
                if trial==3:
                    raise RuntimeError(f'Download failed for {name}/{f}') from None
                time.sleep(2**trial)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(get,spec['files']))
    return folder


def run(data,models,out,device,scale,split,batch,family,dtype):
    frozen=json.loads((Path(__file__).parent/'sources.json').read_text())
    if hashlib.sha256(data.read_bytes()).hexdigest()!=frozen['files'][split]['sha256']:
        raise ValueError('incorrect data file')
    rows=[json.loads(line) for line in data.read_text().splitlines()]
    if split=='tune':
        rows=rows[:24]
    meta={'system':SYSTEM,'python':platform.python_version(),'device':device,
          'torch':torch.__version__,'threads':torch.get_num_threads(),
          'transformers':transformers.__version__,'batch':batch,'split':split,'scale':scale,
          'temperature':0,'subblock':8,'block':32,'threshold':.9,'max_new_tokens':48,'families':{}}
    out.mkdir(parents=True,exist_ok=True)
    print(meta,flush=True)
    targets={'ar':f'Qwen2.5-{scale}-Instruct','fast':f'Fast_dLLM_v2_{scale}'}
    for model_key,name in targets.items():
        if family not in ('both',model_key):
            continue
        path=fetch(models,name)
        mapping=None
        if scale=='7B' and device.startswith('cuda'):
            if torch.cuda.device_count()<2:
                raise RuntimeError('7B in half precision requires two T4 devices in this pilot')
            mapping={'model.embed_tokens':0,'model.rotary_emb':0,'model.norm':1,'lm_head':1,
                     **{f'model.layers.{i}':int(i>=14) for i in range(28)}}
        model=Qwen25.load(path,device=device,dtype=None if dtype=='auto' else getattr(torch,dtype),device_map=mapping)
        if model.family!=model_key:
            raise ValueError('family mismatch')
        if device.startswith('cuda'):
            for d in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(d)
        print(model_key,'ready',flush=True)
        generated=[]
        with (out/f'{model_key}.jsonl').open('w') as stream:
            for src,r in zip(rows,model.generate(rows,system=SYSTEM,max_new_tokens=48,batch_size=batch),strict=True):
                if src['source']!=r['source']:
                    raise ValueError('question order changed')
                generated.append(r)
                stream.write(json.dumps(r,ensure_ascii=False)+'\n')
                if len(generated)%batch==0:
                    stream.flush()
                    print(model_key,len(generated),round(r['seconds'],3),'seconds/example',flush=True)
        info=metrics(generated)
        info['dtype']=str(model.model.dtype)
        info['revision']=SOURCES[name]['revision']
        info['peak_rss_process_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if device.startswith('cuda'):
            info['gpu']=[torch.cuda.get_device_name(d) for d in range(torch.cuda.device_count())]
            info['peak_vram_bytes']=[torch.cuda.max_memory_allocated(d) for d in range(torch.cuda.device_count())]
        meta['families'][model_key]=info
        print(model_key,info,flush=True)
        (out/'stats.json').write_text(json.dumps(meta,indent=2)+'\n')
        del model
        gc.collect()
        if device.startswith('cuda'):
            torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','models','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--device',default='cpu')
    p.add_argument('--scale',default='1.5B',choices=('1.5B','7B'))
    p.add_argument('--split',default='tune',choices=('tune','pilot','validation','test'))
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--family',default='both',choices=('ar','fast','both'))
    p.add_argument('--dtype',default='auto',choices=('auto','float32','bfloat16','float16'))
    run(**vars(p.parse_args()))
