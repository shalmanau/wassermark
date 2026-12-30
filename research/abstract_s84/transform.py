"""Generate attack caches for all sentences, without messages or alignments."""
import argparse
import gc
import json
from pathlib import Path
import time

from research.rewriting.generate import Paraphraser
from wassermark.encoders import Translator, batches


def main(work, models):
    import torch
    torch.set_num_threads(3)
    docs = json.loads((work/'corpus.json').read_text())
    for task in ('mt', 'rephrase'):
        for lang in ('ru', 'en'):
            output = work / f'{lang}-{task}.json'
            if output.exists():
                continue
            begin = time.monotonic()
            texts = list(dict.fromkeys(t for d in docs if d['lang']==lang for t in d['sentences']))
            print(lang,task,len(texts),flush=True)
            result = {}
            if task == 'mt':
                model = Translator(models/('ru-en' if lang=='ru' else 'en-ru'))
                result = dict(zip(texts, model.translate(texts,batch_size=12,max_new_tokens=160),strict=True))
            else:
                model = Paraphraser(models/('ru-t5' if lang=='ru' else 'paws-t5'),lang)
                for _, group in batches(texts, 8):
                    result.update(zip(group,model.transform(group),strict=True))
                    print(len(result),round(time.monotonic()-begin,2),flush=True)
            output.write_text(json.dumps(result,ensure_ascii=False,indent=2))
            del model
            gc.collect()
            print(lang,task,round(time.monotonic()-begin,2),flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('work', type=Path)
    cli.add_argument('models', type=Path)
    args = cli.parse_args()
    main(args.work,args.models)
