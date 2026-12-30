"""S126. Precompute paraphrases of the public cover and alternatives, then replay."""
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import subprocess
import time

from research.meaning_multiview.prepare import Edit,phrases,src_id
from research.meaning_multiview.protected import project,solve
from research.meaning_multiview.replay import readings
from research.meaning_multiview.joint import render
from wassermark.meaning_editor import sentences
from wassermark.meaning_style import surface
from wassermark.meaning_text import words

HERE=Path(__file__).parent
ROOT=HERE.parents[1]
ASSETS=Path('/kaggle/temp/inference')
SPECS=json.loads((HERE.parent/'meaning_capacity/models.json').read_text())['rut5']


class Paraphrase:
    def __init__(self,path,source,device='cuda',dtype='float16'):
        import ctranslate2
        from sentencepiece import SentencePieceProcessor
        self.model=ctranslate2.Translator(str(path),compute_type=dtype,device=device,
                                         intra_threads=1)
        self.tokenizer=SentencePieceProcessor(model_file=str(source))
        self.fallbacks=Counter()

    def generate(self,s,width):
        x=self.tokenizer.encode(' '.join(s.split()),out_type=str)+['</s>']
        if len(x)<=384:
            z=self.model.translate_batch([x],beam_size=width,max_batch_size=1,max_input_length=0,
                    max_decoding_length=int(len(x)*1.5)+15,return_end_token=True,disable_unk=True)[0].hypotheses[0]
            if z and z[-1]=='</s>':
                out=' '.join(self.tokenizer.decode(z[:-1]).split())
                if out and (not words(s) or words(out)):return out
        parts=s.split()
        if len(parts)<4:
            self.fallbacks['unmodified']+=1
            return s
        self.fallbacks['split']+=1
        half=len(parts)//2
        return self.generate(' '.join(parts[:half]),width)+' '+self.generate(' '.join(parts[half:]),width)


def select_article(data,paraphrases):
    doc=data['doc']
    raw=[Edit(**e) for e in data['inputs']]
    accepted=set(surface(doc['text'],raw))
    lookup=data['translations']
    views={'R':lambda s:s,'E':lambda s:lookup[src_id(s)][0],
           'P':lambda s:paraphrases[src_id(s)],'T':lambda s:lookup[src_id(s)][1]}
    metrics={}
    nominated=None
    for channels,kind in [('REPT','A'),('REP','A'),('REPT','B'),('REP','B'),('RP','A'),('RP','B')]:
        profiles=kind*len(channels)
        mv,pr=project(doc,raw,[views[c] for c in channels],profiles)
        mv=[m for m in mv if all(e in accepted for e in m.changes)]
        key=channels+'-'+kind
        attempts=[]
        for mail in ('да','h','я','036cf7c6aea61b1f'):
            stats,packet=solve(doc,mv,pr,mail)
            stats.update(success=packet is not None)
            attempts.append(stats)
            if packet and not nominated and len(mail)<=2:
                nominated=(channels,kind,mail,packet)
        metrics[key]=attempts
        print('checked',key,[int(a['success']) for a in attempts],flush=True)
    return metrics,nominated,views


def enable_blas():
    """CT2 4.9 targets CUDA 12, even when the image ships PyTorch for 13."""
    import ctypes
    import sys
    try:
        ctypes.CDLL('libcublas.so.12',mode=ctypes.RTLD_GLOBAL)
        return
    except OSError:
        pass
    roots=[Path(s)/'nvidia/cublas/lib' for s in sys.path if s]
    folder=next((s for s in roots if (s/'libcublas.so.12').exists()),None)
    if not folder:
        local=ASSETS/'cublas12'
        subprocess.run([sys.executable,'-m','pip','install','-q','--no-deps','--target',str(local),
                        'nvidia-cublas-cu12==12.8.4.1'],check=True)
        folder=local/'nvidia/cublas/lib'
    for name in ('libcublasLt.so.12','libcublas.so.12'):
        ctypes.CDLL(str(folder/name),mode=ctypes.RTLD_GLOBAL)


def main():
    enable_blas()
    import ctranslate2
    from research.meaning_gate.run import fetch
    t=time.monotonic()
    data=json.loads((ROOT/'input.json').read_text())
    doc=data['doc']
    reference=json.loads((HERE/'index.json').read_text())[2]
    if doc['id']!=reference['id'] or src_id(doc['text'])!=reference['sha256']:
        raise ValueError('not the public development article')
    folder=ASSETS/'ru-t5'
    fetch(SPECS,folder)
    subprocess.run(['ct2-transformers-converter','--model',str(folder),'--output_dir',
                    str(ASSETS/'rut5-ct2'),'--quantization','float16'],check=True)
    import torch
    net=Paraphrase(ASSETS/'rut5-ct2',folder/'spiece.model')
    raw=[Edit(**e) for e in data['inputs']]
    unique={src_id(s):s for _,_,_,opts in phrases(doc,raw) for s,_ in opts}
    info=dict(model=SPECS['repo'],device=torch.cuda.get_device_name(0),
              runtime=ctranslate2.__version__,loaded=round(time.monotonic()-t,2))
    print('ready',len(unique),info,flush=True)
    cache={}
    start=time.monotonic()
    with Path('paraphrases.jsonl').open('w') as stream:
        for i,(k,s) in enumerate(unique.items(),1):
            cache[k]=net.generate(s,1)
            print(json.dumps([k,cache[k]],ensure_ascii=False),file=stream)
            if i%100==0:print('jobs',i,round(time.monotonic()-t,2),flush=True)
    info.update(sender=round(time.monotonic()-start,2),fallbacks=dict(net.fallbacks),count=len(unique))
    started=time.monotonic()
    runs,nominee,views=select_article(data,cache)
    info.update(search_seconds=round(time.monotonic()-started,2),runs=runs)
    def save():
        info['elapsed']=round(time.monotonic()-t,2)
        Path('multi.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
    save()
    if not nominee:return
    channels,kind,mail,packet=nominee
    Path('packet.json').write_text(json.dumps(asdict(packet),ensure_ascii=False))
    print('selected',channels,kind,mail,len(packet.edits),flush=True)
    info.update(channels=channels,mode=kind,message=mail,edits=len(packet.edits),checks={})
    for name in ('R','E','T'):
        text=packet.text if name=='R' else render(packet.text,views[name])
        Path(name+'.txt').write_text(text)
        info['checks'][name]=readings(text,mail)
    save()
    original=[s for _,s in sentences(packet.text)]
    for width in (1,3):
        # Fresh model, no cached calls inside generate, complete final article.
        del net
        net=Paraphrase(ASSETS/'rut5-ct2',folder/'spiece.model')
        lines=[]
        start=time.monotonic()
        for i,s in enumerate(original,1):
            lines.append(net.generate(s,width))
            if i%100==0:print('jobs replay',width,i,round(time.monotonic()-t,2),flush=True)
        text=' '.join(lines)
        name='P'+str(width)
        Path(name+'.txt').write_text(text)
        info['checks'][name]=dict(**readings(text,mail),seconds=round(time.monotonic()-start,2),
           phrases=len(lines),different=sum(words(a)!=words(b) for a,b in zip(original,lines,strict=True)),
           mismatch=sum(views['P'](a)!=b for a,b in zip(original,lines,strict=True)),fallbacks=dict(net.fallbacks))
        print('checked',name,info['checks'][name],flush=True)
        save()


if __name__=='__main__':main()
