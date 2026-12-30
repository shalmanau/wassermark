"""CPU contingency if the pinned Russian model fails to download remotely.

Use the same pinned T5 models with dynamic int8 linear layers and greedy
generation. Keep these exploratory results separate from GPU three-beam runs.
"""
from pathlib import Path
import sys
import time
import json
import torch

from research.rewriting.generate import Paraphraser
from wassermark.encoders import batches

def run(work,models,lang):
    torch.set_num_threads(3 if lang=='ru' else 1)
    docs = json.loads((work/'corpus.json').read_text())
    texts = list(dict.fromkeys(t for d in docs if d['lang']==lang for t in d['sentences']))
    model = Paraphraser(models/('ru-t5' if lang=='ru' else 'paws-t5'),lang)
    torch.ao.quantization.quantize_dynamic(model.model,{torch.nn.Linear},dtype=torch.qint8,inplace=True)
    start = time.monotonic()
    result = {}
    for _,group in batches(texts,24):
        x = [('paraphrase: ' if lang=='en' else '')+s for s in group]
        batch = model.tok(x, padding=True, truncation=False, return_tensors='pt')
        with torch.inference_mode():
            out = model.model.generate(**batch,do_sample=False,num_beams=1,
                                       encoder_no_repeat_ngram_size=6,max_new_tokens=96)
        result.update(zip(group,model.tok.batch_decode(out,skip_special_tokens=True),strict=True))
        print(lang,len(result),round(time.monotonic()-start,2),flush=True)
    (work/f'{lang}-cpu.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
