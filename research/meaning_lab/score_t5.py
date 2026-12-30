"""Both conditional directions, cached exact identity scores for the source."""
import json
from pathlib import Path
import sys
import time

def main(work,models):
    import ctranslate2
    from sentencepiece import SentencePieceProcessor
    tok=SentencePieceProcessor(model_file=str(models/'ru-t5/spiece.model'))
    net=ctranslate2.Translator(str(work/'rut5-ct2'),compute_type='int8',intra_threads=1)
    examples=list(enumerate(map(json.loads,(work/'judge.jsonl').read_text().splitlines())))
    start=time.perf_counter()
    file=work/'t5_scores.jsonl'
    done={row[0] for row in map(json.loads,file.read_text().splitlines())} if file.exists() else set()
    examples.sort(key=lambda t:(t[1]['kind']!='control',len(t[1]['s'])))
    examples=[v for v in examples if v[0] not in done]
    with file.open('a') as out:
        for j in range(0,len(examples),6):
            rows=examples[j:j+6]
            a,b=[],[]
            for i,r in rows:
                x,y=tok.encode([r['s'],r['t']],out_type=str)
                a.extend((x+['</s>'],y+['</s>']))
                b.extend((y,x))
            if not a:continue
            data=net.score_batch(a,b,max_input_length=0)
            for k,(i,_) in enumerate(rows):
                scores=[sum(v.log_probs) for v in data[k*2:k*2+2]]
                out.write(json.dumps([i,*[round(s,5) for s in scores]])+'\n')
            if j%60==0:
                out.flush()
                print(j,round(time.perf_counter()-start,1),flush=True)

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
