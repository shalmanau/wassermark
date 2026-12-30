"""Generate and inspect alternative local rewrites on CPU, offline only."""
from pathlib import Path
import argparse
import time
import json

def batches(rows,n):
    for i in range(0,len(rows),n):
        yield rows[i:i+n]


def generate(src,ctdir,spiece,beam=5):
    import ctranslate2
    from sentencepiece import SentencePieceProcessor
    tok=SentencePieceProcessor(model_file=str(spiece))
    net=ctranslate2.Translator(str(ctdir),intra_threads=1,compute_type="int8")
    inputs=sorted(((i,tok.encode(s,out_type=str)+['</s>']) for i,s in enumerate(src)), key=lambda a:len(a[1]))
    for batch in batches(inputs,6):
        obs=net.translate_batch([x for _,x in batch],beam_size=beam,num_hypotheses=beam,
                                max_decoding_length=int(max(len(x) for _,x in batch)*1.3)+12,
                                return_scores=True, return_end_token=True,disable_unk=True)
        for (i,_),o in zip(batch,obs,strict=True):
            yield dict(i=i,s=src[i],alts=[dict(s=tok.decode(h[:-1]),score=round(v,5))
                                          for h,v in zip(o.hypotheses,o.scores,strict=True)
                                          if h and h[-1]=='</s>'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for arg in ('models','ctdir','corpus','out'):cli.add_argument(arg,type=Path)
    opt = cli.parse_args()
    start = time.perf_counter()
    docs=json.loads(opt.corpus.read_bytes())[:6]
    with opt.out.open('w') as stream:
        for doc in docs:
            for rec in generate(doc['sentences'],opt.ctdir,opt.models/'ru-t5/spiece.model',beam=6):
                stream.write(json.dumps({**rec,'doc':doc['id']},ensure_ascii=False)+'\n')
                stream.flush()
            print(doc['id'],round(time.perf_counter()-start,2),flush=True)
