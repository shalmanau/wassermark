"""Private T5 transformation job. No payloads or source sentence IDs as model inputs."""
from pathlib import Path
import json
import time
import torch
from research.rewriting.weights import fetch
from research.rewriting.generate import Paraphraser
from wassermark.encoders import batches


def main():
    root = Path(__file__).resolve().parents[2]
    models = root/'models'
    t = time.monotonic()
    report = dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__)
    fetch(models)
    report['load_s'] = time.monotonic()-t
    docs = json.loads((root/'corpus.json').read_text())
    for lang in ('ru','en'):
        texts = list(dict.fromkeys(t for d in docs if d['lang']==lang for t in d['sentences']))
        p = Paraphraser(models/('ru-t5' if lang=='ru' else 'paws-t5'),lang)
        p.model.cuda()
        result = {}
        for _, group in batches(texts,8):
            x = [('paraphrase: ' if lang=='en' else '')+s for s in group]
            batch = p.tok(x, padding=True, truncation=False, return_tensors='pt').to('cuda')
            with torch.inference_mode():
                out = p.model.generate(**batch,do_sample=False,num_beams=3,
                                       encoder_no_repeat_ngram_size=6,max_new_tokens=96)
            result.update(zip(group,p.tok.batch_decode(out,skip_special_tokens=True),strict=True))
        Path(f'{lang}-rephrase.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        del p
        print(lang,len(result),time.monotonic()-t)
    report.update(elapsed_s=time.monotonic()-t,peak_bytes=torch.cuda.max_memory_allocated())
    Path('run.json').write_text(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
