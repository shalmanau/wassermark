"""RuCoLA acceptability on order variants. Does not estimate factuality."""
import json
from pathlib import Path
import argparse
from time import perf_counter

def rate(samples, model_path, batch=16):
    import torch
    from transformers import AutoModelForSequenceClassification,AutoTokenizer
    torch.set_num_threads(1)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,attn_implementation="eager",reference_compile=False,
        use_safetensors=True,trust_remote_code=False,local_files_only=True).eval()
    tok=AutoTokenizer.from_pretrained(model_path,trust_remote_code=False,local_files_only=True)
    data = {}
    t = perf_counter()
    ordered = sorted(set(samples),key=len)
    with torch.inference_mode():
        for j in range(0,len(ordered),batch):
            lines=ordered[j:j+batch]
            x=tok(lines,padding=True,truncation=False,return_tensors="pt",return_token_type_ids=False)
            probs=model(**x).logits.softmax(1)[:,1].tolist()
            data.update(zip(lines,probs))
    print(len(ordered),round(perf_counter()-t,3),'s',flush=True)
    return data


def main():
    cli=argparse.ArgumentParser()
    for arg in ('model','pairs','out'):cli.add_argument(arg,type=Path)
    opt = cli.parse_args()
    pairs = [p for p in json.loads(opt.pairs.read_bytes()) if p['id'].startswith('ru-')]
    samples = [p[k] for p in pairs for k in ('from','to')]
    scores = rate(samples,opt.model)
    out = [{**p,'before':scores[p['from']],'after':scores[p['to']]} for p in pairs]
    opt.out.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print(len(pairs),sum(p['after']>=.9 for p in out),sum(p['before']>=.9 for p in out))

if __name__=='__main__':main()
