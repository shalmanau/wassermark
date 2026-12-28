"""Greedy decoding for paired Qwen2.5 and Fast-dLLM v2 checkpoints.

The pinned Qwen2 decoder in transformers provides the common network.
Diffusion uses bidirectional attention *within* a 32-token block, shifts
the prediction by one and caches only complete blocks. No remote code.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import torch

SOURCES = json.loads(Path(__file__).with_suffix('.json').read_text())
PAD, START, END, MASK = 151643, 151644, 151645, 151665
BLOCK = 32


def chat_text(prompt, system):
    """Single-turn chat template shared by both Qwen2.5 variants."""
    return (f'<|im_start|>system\n{system}<|im_end|>\n'
            f'<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verify(path):
    spec=SOURCES[path.name]
    for f,h in spec['files'].items():
        if digest(path/f)!=h:
            raise ValueError(f'Unexpected file {path.name}/{f}')
    return spec


def attention(padding, past, width, block=BLOCK):
    """Boolean True = attend. Left padding must be a multiple of block."""
    keys=torch.arange(past+width,device=padding.device)
    target=keys[past:]
    structure=target[:,None]//block >= keys[None,:]//block
    allowed=structure[None,None] & (keys[None,None,None,:]>=padding[:,None,None,None])
    positions=(target[None,:]-padding[:,None]).clamp_min(0)
    return allowed,positions


def padding_plan(prompts, max_new_tokens, device):
    if not prompts or any(not len(p) or MASK in p for p in prompts):
        raise ValueError('supply non-empty, unmasked prompts')
    if max_new_tokens<1:
        raise ValueError('positive target length required')
    sizes=[len(p) for p in prompts]
    past=max(sizes)//BLOCK*BLOCK
    padding=[past-len(p)//BLOCK*BLOCK for p in prompts]
    ends=[n+z for n,z in zip(sizes,padding,strict=True)]
    width=(max(ends)+max_new_tokens+BLOCK-1)//BLOCK*BLOCK
    ids=torch.tensor([[PAD]*z+list(p)+[MASK]*(width-n)
                      for p,z,n in zip(prompts,padding,ends,strict=True)],device=device)
    return ids,past,torch.tensor(padding,device=device),torch.tensor(ends,device=device)


def take_slots(logits, open_slots, threshold):
    """Freeze each confident prediction and the most confident remaining one.

    Avoid sampling PAD, MASK or a control token as ordinary content.
    An empty row is a no-op, important when earlier rows have already ended.
    """
    if not 0<=threshold<=1:
        raise ValueError('invalid confidence threshold')
    allowed=logits[...,:END+1].float().clone()
    allowed[...,START]=-torch.inf
    prob,choice=allowed.softmax(-1).max(dim=-1)
    prob=prob.masked_fill(~open_slots,-torch.inf)
    take=prob>threshold
    take.scatter_(1,prob.argmax(-1,keepdim=True),True)
    return choice,take & open_slots


def visible(x):
    out=[]
    for row in x.tolist():
        k=next((i for i,tok in enumerate(row) if tok>=PAD),len(row))
        if k<len(row) and row[k] not in (PAD,END):
            raise RuntimeError('invalid control token in generation')
        out.append(row[:k])
    return out


class Qwen25:
    def __init__(self,model,tokenizer,family):
        if family not in ('ar','fast'):
            raise ValueError('unknown model')
        self.model=model.eval()
        self.tokenizer=tokenizer
        self.family=family
        self.device=model.device

    @classmethod
    def load(cls,path,device='cpu',dtype=None,device_map=None):
        from tokenizers import Tokenizer
        from transformers import Qwen2Config,Qwen2ForCausalLM
        path=Path(path)
        spec=verify(path)
        family='fast' if spec['repo'].startswith('Efficient-Large-Model/') else 'ar'
        config=json.loads((path/'config.json').read_text())
        if family=='fast' and config.get('bd_size')!=BLOCK:
            raise ValueError('unsupported block length')
        for field in ('auto_map','architectures','model_type','torch_dtype','dtype'):
            config.pop(field,None)
        config=Qwen2Config(**config)
        if set(config.layer_types)!={'full_attention'}:
            raise ValueError('partial attention unsupported')
        if dtype is None:
            dtype=torch.float32 if torch.device(device).type=='cpu' else torch.float16
        model=Qwen2ForCausalLM.from_pretrained(path,config=config,dtype=dtype,local_files_only=True,
                attn_implementation='sdpa',use_safetensors=True,device_map=device_map)
        if device_map is None:
            model=model.to(device)
        return cls(model,Tokenizer.from_file(str(path/'tokenizer.json')),family)

    @torch.inference_mode()
    def block_logits(self,ids,padding,positions,*,cache=None,update=False):
        """Forward possibly with a complete-block prefix. positions are local indices."""
        if self.family!='fast':
            raise ValueError('use Fast-dLLM weights for block attention')
        past=0 if cache is None else cache.get_seq_length()
        if past%BLOCK or ids.shape[1]%BLOCK:
            raise ValueError('diffusion calls require whole blocks')
        mask,pos=attention(padding,past,ids.shape[1])
        out=self.model.model(input_ids=ids,position_ids=pos,
                   attention_mask={'full_attention':mask},past_key_values=cache,
                   use_cache=(update or cache is not None))
        selected=out.last_hidden_state.index_select(1,positions)
        if cache is not None and not update:
            cache.crop(past)
        return self.model.lm_head(selected).to(ids.device),out.past_key_values

    @torch.inference_mode()
    def sample_fast(self,prompts,*,max_new_tokens=48,threshold=.9,subblock=8):
        if subblock<1 or BLOCK%subblock or not 0<=threshold<=1:
            raise ValueError('invalid subblock or threshold')
        ids,past,pads,ends=padding_plan(prompts,max_new_tokens,self.device)
        if ids.size(1)>self.model.config.max_position_embeddings:
            raise ValueError('prompt and output too long')
        calls=0
        cache=None
        cols=torch.arange(ids.size(1),device=self.device)
        gen=(cols[None]>=ends[:,None]) & (cols[None]<ends[:,None]+max_new_tokens)

        def pending():
            stop=gen & ((ids==END)|(ids==PAD))
            before=stop.cumsum(-1)==0
            return (ids==MASK) & gen & before

        def finalize(start,end):
            nonlocal calls,cache
            logits,cache=self.block_logits(ids[:,start:end],pads,
                    cols[end-start-1:end-start],cache=cache,update=True)
            calls+=1
            top=logits[:,0,:END+1].clone()
            top[:,START]=-torch.inf
            # At a block boundary the next token is the causal prediction
            # of the previous, now complete, block. Preserve prompt remainders.
            ids[:,end]=torch.where(pending()[:,end],top.argmax(-1),ids[:,end])

        if past:
            finalize(0,past)
        for start in range(past,ids.size(1),BLOCK):
            if not pending().any():
                break
            block=ids[:,start:start+BLOCK]
            for j in range(0,BLOCK,subblock):
                view=block[:,j:j+subblock]
                # Model uses h[t-1] to predict x[t]. Local 0 is already
                # supplied by the preceding block or the nonempty prompt.
                slots=(cols[j:j+subblock]-1).clamp_min(0)
                for _ in range(subblock):
                    left=pending()[:,start+j:start+j+subblock]
                    if not left.any():
                        break
                    logits,_=self.block_logits(block,pads,slots,cache=cache)
                    calls+=1
                    choice,take=take_slots(logits,(view==MASK)&left.any(-1,keepdim=True),threshold)
                    view.copy_(torch.where(take,choice,view))
            if start+BLOCK<ids.size(1) and pending().any():
                finalize(start,start+BLOCK)
        if pending().any():
            raise RuntimeError('unfilled visible slot')
        return visible(ids.gather(1,ends[:,None]+cols[None,:max_new_tokens])),calls

    @torch.inference_mode()
    def sample_ar(self,prompts,*,max_new_tokens=48):
        if not prompts or any(not len(p) for p in prompts) or max_new_tokens<1:
            raise ValueError('invalid length or prompts')
        if self.family!='ar':
            raise ValueError('use Qwen2.5 weights for causal generation')
        n=max(map(len,prompts))
        x=torch.tensor([[PAD]*(n-len(p))+list(p) for p in prompts],device=self.device)
        mask=torch.arange(n,device=x.device)[None]>=n-torch.tensor(list(map(len,prompts)),device=x.device)[:,None]
        out=self.model.generate(input_ids=x,attention_mask=mask.long(),do_sample=False,
                max_new_tokens=max_new_tokens,eos_token_id=[END,PAD],pad_token_id=PAD,
                repetition_penalty=1.,top_p=1.,temperature=1.,top_k=50,use_cache=True)
        return visible(out[:,n:]),out.size(1)-n

    def generate(self,rows,*,system,batch_size=4,max_new_tokens=48):
        if batch_size<1:
            raise ValueError('invalid batch size')
        sample=self.sample_fast if self.family=='fast' else self.sample_ar
        for i in range(0,len(rows),batch_size):
            group=rows[i:i+batch_size]
            start=time.perf_counter()
            strings=[chat_text(row['prompt'],system) for row in group]
            prompts=[v.ids for v in self.tokenizer.encode_batch(strings,add_special_tokens=False)]
            all_ids,calls=sample(prompts,max_new_tokens=max_new_tokens)
            texts=self.tokenizer.decode_batch(all_ids,skip_special_tokens=False)
            secs=(time.perf_counter()-start)/len(group)
            for row,ids,text in zip(group,all_ids,texts,strict=True):
                yield dict(**row,completion=text,n_tokens=len(ids),seconds=secs,
                           forward_calls_batch=calls,batch_size=len(group))
