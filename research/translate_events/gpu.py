"""Private batch editor. It sees only instructions and plain input texts."""
import json
import hashlib
from pathlib import Path
import platform
import sys
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from research.qwen.q2 import SOURCES, fetch

HERE=Path(__file__).parent
SPEC=json.loads((HERE/"source.json").read_bytes())
BATCH=12


def load_data(data,digest):
    raw=data.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==digest
    rows=[json.loads(line) for line in raw.splitlines()]
    assert len({r["id"] for r in rows})==len(rows)>0
    assert all(set(r)=={"id","input","instruction","limit"} and 1<=r["limit"]<=1024 for r in rows)
    return rows


def prepare(rows,tokenizer):
    packed=[]
    for row in rows:
        prompt=tokenizer.apply_chat_template(
            [{"role":"user","content":row["instruction"]+"\n\n"+row["input"]}],
            tokenize=False,add_generation_prompt=True)
        ids=tokenizer.encode(prompt,add_special_tokens=False)
        assert ids and len(ids)<2048
        packed.append((row["limit"],len(ids),row["id"],ids))
    batches=[]
    for limit in sorted({p[0] for p in packed}):
        plan=sorted(p for p in packed if p[0]==limit)
        batches.extend(plan[i:i+BATCH] for i in range(0,len(plan),BATCH))
    return batches


def tokenizer_from(path):
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False,
                                      padding_side="left",use_fast=True)
    assert tok.pad_token_id==120002 and tok.eos_token_id==120020
    return tok


@torch.inference_mode()
def run(data,models,out,digest):
    start=time.perf_counter()
    torch.manual_seed(631935)
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    dev="cuda:0"
    out.mkdir(exist_ok=True,parents=True)
    rows=load_data(data,digest)
    name="HY-MT1.5-1.8B"
    SOURCES[name]=SPEC
    path=fetch(models,name)
    fetched=time.perf_counter()
    tok=tokenizer_from(path)
    batches=prepare(rows,tok)
    model=AutoModelForCausalLM.from_pretrained(
        path,local_files_only=True,trust_remote_code=False,use_safetensors=True,
        dtype=torch.float16,attn_implementation="sdpa",device_map=dev).eval()
    assert model.generation_config.eos_token_id==120020 and model.generation_config.repetition_penalty==1.05
    model.generation_config.do_sample=False
    model.generation_config.temperature=1.
    model.generation_config.top_p=1.
    model.generation_config.top_k=50
    torch.cuda.synchronize()
    loaded=time.perf_counter()
    print("ready",len(rows),len(batches),round(loaded-start,2),flush=True)
    steps=[]
    total=0
    with (out/"outputs.jsonl").open("w") as f:
        for i,batch in enumerate(batches):
            limit=batch[0][0]
            args=tok.pad({"input_ids":[p[3] for p in batch]},padding=True,return_tensors="pt").to(dev)
            n=args["input_ids"].shape[1]
            assert args["attention_mask"].sum(dim=1).tolist()==[p[1] for p in batch]
            t=time.perf_counter()
            gen=model.generate(**args,do_sample=False,max_new_tokens=limit,pad_token_id=tok.pad_token_id)
            ans=gen[:,n:].cpu().tolist()
            delta=time.perf_counter()-t
            steps.append({"batch":i,"rows":len(batch),"prefix":n,"suffix":len(ans[0]),"seconds":delta})
            for p,ids in zip(batch,ans,strict=True):
                truncated=not any(k in ids for k in (120020,120002))
                ids=[k for k in ids if k!=tok.pad_token_id]
                text=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                f.write(json.dumps(dict(id=p[2],prompt=p[1],limit=limit,batch=i,tokens=len(ids),
                                        capped=truncated,text=text),ensure_ascii=False)+"\n")
            total+=len(batch)
            f.flush()
            print("edited",total,"of",len(rows),round(delta,2),round(time.perf_counter()-start,1),flush=True)
    report=dict(data=digest,model=SPEC['repo'],revision=SPEC['revision'],fetch_s=fetched-start,
                load_s=loaded-fetched,elapsed_s=time.perf_counter()-start,batches=steps,n=total,
                python=platform.python_version(),torch=torch.__version__,transformers=transformers.__version__,
                device=torch.cuda.get_device_name(0),peak=torch.cuda.max_memory_allocated(0),batch=BATCH)
    (out/"run.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:4]),sys.argv[4])
