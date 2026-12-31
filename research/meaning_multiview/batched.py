"""Measure batching as a source of drift on the public S126 article."""
import json
from pathlib import Path
import subprocess
import time
from dataclasses import asdict

from research.meaning_multiview.kaggle_t5 import (ASSETS,ROOT,HERE,SPECS,enable_blas,select_article,readings,render,
                         src_id,Edit,phrases,Paraphrase,sentences,words)


def run_batch(model,lines,width=1,block=16,*,strict=False):
    t=time.monotonic()
    model.fallbacks.clear()
    encoded=[model.tokenizer.encode(' '.join(s.split()),out_type=str)+['</s>'] for s in lines]
    order=sorted(range(len(lines)),key=lambda i:len(encoded[i]))
    answers=[None]*len(lines)
    for begin in range(0,len(order),block):
        indices=[i for i in order[begin:begin+block] if len(encoded[i])<=384]
        if not indices:continue
        batch=[encoded[i] for i in indices]
        if begin+64>=len(order):
            print('tail',begin,len(batch),max(map(len,batch)),round(time.monotonic()-t,2),flush=True)
        out=model.model.translate_batch(batch,beam_size=width,max_batch_size=block,
                max_input_length=0,max_decoding_length=int(max(map(len,batch))*1.5)+15,
                return_end_token=True,disable_unk=True)
        for i,r in zip(indices,out,strict=True):
            z=r.hypotheses[0]
            if z and z[-1]=='</s>':
                text=' '.join(model.tokenizer.decode(z[:-1]).split())
                if text and (not words(lines[i]) or words(text)):answers[i]=text
        if begin%160==0:print('jobs',begin,len(order),width,round(time.monotonic()-t,1),flush=True)
    stats=dict(unbatched=answers.count(None))
    print('singles',stats,round(time.monotonic()-t,2),flush=True)
    if strict and stats["unbatched"]>.05*len(lines):
        raise RuntimeError("Too many invalid outputs in the first pass")
    for j,s in enumerate(answers):
        if s is None:answers[j]=model.generate(lines[j],width)
    stats.update(fallbacks=dict(model.fallbacks),seconds=round(time.monotonic()-t,3))
    print("finished",stats,flush=True)
    return answers,stats


def probe(model,values):
    import math
    tokenizer=model.tokenizer
    inputs=[tokenizer.encode(' '.join(s.split()),out_type=str)+['</s>'] for s in values]
    output=model.model.translate_batch(inputs,beam_size=1,max_batch_size=16,
                max_input_length=0,max_decoding_length=int(max(map(len,inputs))*1.5)+15,
                return_end_token=True,disable_unk=True,return_scores=True)
    stats=[]
    for src,r in zip(values,output,strict=True):
        z=r.hypotheses[0]
        text=' '.join(tokenizer.decode(z[:-1]).split()) if z and z[-1]=='</s>' else ''
        stats.append(dict(length=len(z),tail=z[-1] if z else None,finite=math.isfinite(r.scores[0]),
                     usable=bool(words(text)),different=bool(words(text)) and words(src)!=words(text)))
    return stats


def main(check_precision=False):
    enable_blas()
    import ctranslate2
    from research.meaning_gate.run import fetch
    t=time.monotonic()
    data=json.loads((ROOT/'input.json').read_text())
    doc=data['doc']
    reference=json.loads((HERE/'index.json').read_text())[2]
    control=(ROOT/'control.txt').read_text()
    expected=json.loads((HERE/'cpu_multi.json').read_text())
    if (doc['id']!=reference['id'] or src_id(doc['text'])!=reference['sha256']
            or src_id(control)!=expected['checks']['R']['sha256']):
        raise ValueError('input does not match the public article')
    folder=ASSETS/'ru-t5'
    fetch(SPECS,folder)
    subprocess.run(['ct2-transformers-converter','--model',str(folder),'--output_dir',
                    str(ASSETS/'rut5-ct2'),'--quantization','float16'],check=True)
    def fresh():return Paraphrase(ASSETS/'rut5-ct2',folder/'spiece.model')
    raw=[Edit(**e) for e in data['inputs']]
    unique={src_id(s):s for _,_,_,opts in phrases(doc,raw) for s,_ in opts}
    info=dict(model=SPECS['repo'],runtime=ctranslate2.__version__,block=16,loaded=round(time.monotonic()-t,2))
    print('ready',len(unique),info,flush=True)
    model=fresh()
    if check_precision:
        values=sorted(unique.values(),key=len)[450:466]
        print('compare-half',flush=True)
        half=probe(model,values)
        subprocess.run(['ct2-transformers-converter','--model',str(folder),'--output_dir',
                    str(ASSETS/'rut5-full'),'--quantization','float32'],check=True)
        model=Paraphrase(ASSETS/'rut5-full',folder/'spiece.model',dtype='float32')
        full=probe(model,values)
        report={'half':half,'full':full}
        Path('probe.json').write_text(json.dumps(report,indent=2)+'\n')
        info.update(compute='float32')
        print('probe',[(k,sum(x['usable'] for x in v),sum(x['different'] for x in v),
                           sum(x['finite'] for x in v)) for k,v in report.items()],flush=True)
        if not (all(r['finite'] and r['usable'] for r in full) and sum(r['different'] for r in full)>8):
            return
    results,stats=run_batch(model,list(unique.values()),strict=check_precision)
    cache=dict(zip(unique,results,strict=True))
    started=time.monotonic()
    print("start-select",len(cache),flush=True)
    runs,nominee,views=select_article(data,cache)
    info.update(sender=stats,runs=runs,search_seconds=round(time.monotonic()-started,2),checks={})
    def save():
        info['elapsed']=round(time.monotonic()-t,2)
        Path('multi.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
    save()
    if not nominee:return
    channels,kind,mail,packet=nominee
    info.update(channels=channels,mode=kind,message=mail,edits=len(packet.edits))
    Path('packet.json').write_text(json.dumps(asdict(packet),ensure_ascii=False))
    print('selected',channels,kind,mail,len(packet.edits),flush=True)
    for name in ('R','E','T'):
        text=packet.text if name=='R' else render(packet.text,views[name])
        Path(name+'.txt').write_text(text)
        info['checks'][name]=readings(text,mail)
    save()
    for name,s,width,msg in [('P1',packet.text,1,mail),('control',control,1,expected['message']),('P3',packet.text,3,mail)]:
        original=[x for _,x in sentences(s)]
        lines,stats=run_batch(model,original,width,strict=check_precision)
        text=' '.join(lines)
        Path(name+'.txt').write_text(text)
        report=dict(**readings(text,msg),**stats,phrases=len(lines),
                    different=sum(words(a)!=words(b) for a,b in zip(original,lines,strict=True)))
        if name=='control':
            ref=dict(map(json.loads,(ROOT/'reference.jsonl').read_text().splitlines()))
            report['mismatch']=sum(ref[src_id(a)]!=b for a,b in zip(original,lines,strict=True))
        else:
            report['mismatch']=sum(views['P'](a)!=b for a,b in zip(original,lines,strict=True))
        info['checks'][name]=report
        print('checked',name,report,flush=True)
        save()


if __name__=='__main__':main()
