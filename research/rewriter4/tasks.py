"""S16-E. Recreate payloads on the evaluator side; never send labels to the editor."""
from pathlib import Path
import hashlib
import json
import numpy as np
from wassermark.paired_examples import P, key, read, select, unrank
from research.paired_examples.workload import script

HERE=Path(__file__).parent
PROMPTS={
    "paraphrase":("Rewrite this paragraph in natural English for a different textbook. "
                  "Use different wording and sentence structures, keeping the meaning and details. "
                  "Return just the new paragraph.",256),
    "translate":("Translate the following paragraph into natural Russian for a school textbook. "
                 "Return just the translation.",288),
    "short":("Summarize this example in one short English sentence, giving the final result. "
             "Return just that sentence.",96),
}


def cases():
    cases=[]
    for seed in range(631921,631933):
        for d in range(3):
            number=int(np.random.default_rng([631933,seed,d]).integers(65536))
            control=int(np.random.default_rng([631934,seed,d]).integers(P))
            for bits in (0,8,16,None):
                value=None if not bits else number%(1<<bits)
                stages=unrank(control) if bits is None else select(d,key(seed),bits,value)
                text=script(d,stages)
                cases.append(dict(domain=d,seed=seed,bits=bits,value=value,pair=stages,text=text))
    return cases


def rows():
    return [dict(id=i*len(PROMPTS)+j,input=case['text'],instruction=s,limit=n)
            for i,case in enumerate(cases()) for j,(s,n) in enumerate(PROMPTS.values())]


def pack(rows,folder=HERE,filename="gpu",out="rewrites"):
    raw="".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows).encode()
    digest=hashlib.sha256(raw).hexdigest()
    (folder/(filename+"_input.jsonl")).write_bytes(raw)
    sources=["src/wassermark/"+f for f in ("__init__.py","diffusion.py","qwen3.py","qwen25.py","qwen25.json")]
    files=sources+["research/qwen/"+f for f in ("q2.py","prepare.py","check.py","sources.json")]
    spec=dict(entry="research/rewriter4/gpu.py",files=files+["research/rewriter4/source.json"],
              deps=["transformers==4.57.6","accelerate>=1.10,<2"],
              args=["/kaggle/temp/wassermark/questions.jsonl", "/kaggle/temp/models",
                    "/kaggle/working/"+out,digest])
    (folder/(filename+".json")).write_text(json.dumps(spec,indent=2)+"\n")
    return digest


if __name__=="__main__":
    import sys
    from .gpu import prepare, tokenizer_from
    records=cases()
    for r in records:
        h=read(r["text"],key(r["seed"]),alpha=.001)
        assert (h.detected,h.bits,h.value)==(r['bits'] is not None,r['bits'] or 0,r['value']), (h,r)
    tasks=rows()
    batches=prepare(tasks,tokenizer_from(Path(sys.argv[1])))
    print("cases",len(records),"tasks",len(tasks),"batches",len(batches),
          "max input",max(b[-1][1] for b in batches))
    print(pack(tasks))
