"""Optional local reference for the pinned Fast-dLLM v2 checkpoint, never used in serving.

The caller supplies separately downloaded, reviewed upstream files. This
comparison executes only after the two local files match the audited hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types

import numpy as np
import torch
from tokenizers import Tokenizer


HASHES = {'configuration':'760e76af3a1fdf23e70868eea0d221aae186b41eafdfc35222e79e1d14b22f4c',
          'modeling':'7eced912363bdfa22bb5618b68b680a9e8c6c89d775ad5debc116cc0e733d274'}
TEXT = ('<|im_start|>system\nAnswer the science question in one complete, self-contained '
        'English sentence. Do not repeat the question.<|im_end|>\n'
        '<|im_start|>user\nWhy does ice float on water?<|im_end|>\n<|im_start|>assistant\n')


def audited(path):
    package=types.ModuleType('fast_pinned_ref')
    package.__path__=[]
    sys.modules[package.__name__]=package
    for kind,digest in HASHES.items():
        name=package.__name__+'.'+kind
        file=path/(kind+'.py')
        code=file.read_bytes()
        if hashlib.sha256(code).hexdigest()!=digest:
            raise ValueError(f'not the reviewed reference file: {kind}')
        spec=importlib.util.spec_from_file_location(name,file)
        module=importlib.util.module_from_spec(spec)
        sys.modules[name]=module
        exec(compile(code,str(file),'exec'),module.__dict__)
    return module.Fast_dLLM_QwenForCausalLM


@torch.inference_mode()
def run(path,dest,dtype,decode):
    cls=audited(path)
    print('Reference imported',flush=True)
    model=cls.from_pretrained(path,local_files_only=True,use_safetensors=True,
                              dtype=getattr(torch,dtype),attn_implementation='sdpa').eval()
    tok=Tokenizer.from_file(str(path/'tokenizer.json'))
    ids=torch.tensor([tok.encode(TEXT,add_special_tokens=False).ids])
    length=ids.shape[1]
    whole=length//32*32
    assert 32<length<whole+30
    x=torch.nn.functional.pad(ids,(0,whole+32-length),value=151665)
    cols=torch.tensor([whole-1,length-1,length,min(length+4,whole+31)])
    scores=model(x,use_cache=False,logits_to_keep=cols).logits
    cache=model(x[:,:whole],use_cache=True,update_past_key_values=True,logits_to_keep=1)
    result=model(x[:,whole:],use_cache=True,past_key_values=cache.past_key_values,
                 update_past_key_values=False,logits_to_keep=cols[1:]-whole).logits
    combined=torch.cat([cache.logits,result],dim=1)
    diff=(combined.float()-scores.float()).abs()
    print('Reference',length,cols.tolist(),scores.argmax(-1).tolist(),diff.max().item(),flush=True)
    dest.parent.mkdir(parents=True,exist_ok=True)
    np.savez(dest,input=x.numpy(),prefix=length,cols=cols.numpy(),scores=scores.float().numpy(),
             cached=combined.float().numpy(),dtype=dtype)
    if decode:
        output=model.generate(ids,max_new_tokens=64,threshold=.9,small_block_size=8,temperature=0)
        data=dict(tokens=output[0,length:].tolist(),text=tok.decode(output[0,length:].tolist()))
        dest.with_suffix('.json').write_text(json.dumps(data,indent=2)+'\n')
        print(data,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--dtype',choices=('float32','bfloat16'),default='float32')
    p.add_argument('--decode',action='store_true')
    run(**vars(p.parse_args()))
