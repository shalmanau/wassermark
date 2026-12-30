"""Research-only channel through a fixed, locally reproducible English pivot."""
from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
import sys
import time

from wassermark.meaning_text import Edit, words, encode, decode, apply, estimate
from wassermark.meaning_editor import grammar, accept, language, sentences, local_edit
from wassermark.meaning_short import tentative, write_short


class Translator:
    def __init__(self, base, width=1):
        import ctranslate2
        from sentencepiece import SentencePieceProcessor as S
        self.model=ctranslate2.Translator(str(base/'ru-en-ct2'),compute_type='int8',
                                         device='cpu',intra_threads=1)
        self.src,self.tgt=[S(model_file=str(base.parent/f'models/ru-en/{x}.spm')) for x in ('source','target')]
        self.beams=width

    def __call__(self,s):
        x=self.src.encode(' '.join(s.split()),out_type=str)+['</s>']
        result=self.model.translate_batch([x],beam_size=self.beams,max_batch_size=1,
                        max_input_length=0,max_decoding_length=320)[0]
        return ' '.join(self.tgt.decode(result.hypotheses[0]).split())

    def whole(self,s):
        return ' '.join(self(x) for _,x in sentences(s))


def variants(block,offset,edits):
    here=[e for e in edits if offset<=e.start<e.end<=offset+len(block)]
    selected=sorted(here,key=lambda e:e.cost)[:14]
    variants=[]
    for n in range(1,4):
        for subset in combinations(selected,n):
            try:
                new=apply(block,[replace(e,start=e.start-offset,end=e.end-offset) for e in subset])
            except ValueError:
                continue
            if len(list(sentences(new)))!=1:continue
            variants.append((sum(e.cost for e in subset),new,subset))
    return sorted(variants,key=lambda p:(p[0],p[1]))[:12]


def shadow(s,edits,translate):
    parts=[]
    mapping={}
    sent=changed=total=0
    size=0
    for offset,block in sentences(s):
        sent+=1
        z=' '.join(words(translate(block)))
        parts.append(z)
        opts=variants(block,offset,edits)
        changed+=bool(opts)
        for cost,new,subset in opts:
            total+=1
            q=' '.join(words(translate(new)))
            if not z or not q or q==z:continue
            # One complete alternative per sentence. Keep both boundary links
            # in the compact projection. Adjacent spans cannot both be used.
            e=Edit(size,size+len(z),q,cost,'pivot')
            mapping.setdefault(e,subset)
        size+=len(z)+2
    return '. '.join(parts),mapping,dict(sentences=sent,mutable=changed,translated=total)


def read(english,short):
    if short:return tentative(english)
    got=decode(english)
    return got.message if got else None


def pilot(s,edits,translator,work,details,payloads):
    t=time.monotonic()
    text,mapping,size=shadow(s,edits,translator)
    size.update(seconds=round(time.monotonic()-t,3),choices=len(mapping),
                upper=round(estimate(text,mapping),2),direct_upper=round(estimate(s,edits),2))
    results=[]
    for mode,msg in payloads:
        short=mode=='weak'
        fn=write_short if short else lambda s,m,e:encode(s,m,e,protect=False)
        packet=fn(text,msg,mapping)
        direct=fn(s,msg,edits)
        stat=dict(mode=mode,message=msg,plain=bool(direct),projected=bool(packet))
        if packet:
            e=tuple(y for x in packet.edits for y in mapping[x])
            rendered=apply(s,e)
            assert rendered!=s
            t=time.monotonic()
            english=Translator(work).whole(rendered)
            stat.update(read_time=round(time.monotonic()-t,3),edits=len(e),same=words(english)==words(packet.text),
                        exact=read(english,short)==msg)
            details.append(dict(text=rendered,en=english,weak=short,message=msg))
        results.append(stat)
    return dict(**size,results=results)


def run(work,group,out):
    out.mkdir(exist_ok=True,parents=True)
    records=[]
    details=[]
    translate=Translator(work)
    if group=='long':
        rows=json.loads((work/'long/long.json').read_text())
    else:
        rows=[dict(id=f.stem,**json.loads(f.read_text())) for f in sorted((work/group).glob('*.json')) if f.stem!='metrics']
    for r in rows:
        s=r['text']
        if group=='long':
            edits=[accept(p) for a,b in sentences(s) for p in grammar(b,a,work/'runtime/parser',language(b))
                   if not p.edit.kind.endswith(('-passive','-active'))]
        else:
            edits=[Edit(**e) for e in r['edits'] if not e['kind'].endswith(('-passive','-active'))]
        payloads=[('normal','h'),('weak','h')]
        if group=='long':payloads.extend([('normal','да'),('normal','6wYqT2Zp')])
        doc=[]
        res=pilot(s,edits,translate,work,doc,payloads)
        details.extend(dict(id=r['id'],**v) for v in doc)
        records.append(dict(id=r['id'],words=len(words(s)),**res))
        print(r['id'],res['seconds'],res['upper'],res['direct_upper'],[p.get('exact','-') for p in res['results']],flush=True)
        for name,content in [('metrics',records),('private',details)]:
            (out/f'{name}.json').write_text(json.dumps(content,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
