"""Private T5 transformation job. No payloads or source sentence IDs as model inputs."""
from pathlib import Path
import json
import time
import torch
import requests
from research.rewriting.weights import fetch, MANIFEST, sha
from research.rewriting.generate import Paraphraser
from wassermark.encoders import batches


def weights(models):
    # A previous CDN response returned HTTP 502 late in the second download.
    # Resume in ranges and validate the same pinned length and SHA-256.
    try:
        fetch(models)
        return
    except requests.RequestException:
        print("Retry public model files with bounded requests")
    for name,pin in json.loads(MANIFEST.read_bytes()).items():
        folder = models/name
        folder.mkdir(exist_ok=True,parents=True)
        for file,spec in pin['files'].items():
            dst = folder/file
            if dst.exists():
                continue
            url = f"https://huggingface.co/{pin['repo']}/resolve/{pin['revision']}/{file}"
            size = spec['bytes']
            tmp = dst.with_suffix('.tmp')
            start = 0
            with tmp.open('wb') as f:
                while start < size:
                    stop = min(start+64*1024**2,size)-1
                    for attempt in range(4):
                        try:
                            r = requests.get(url,params={'download':'true','part':start,'try':attempt},
                                             headers={'Range':f'bytes={start}-{stop}'},timeout=(12,60))
                            r.raise_for_status()
                            if r.status_code==200 and len(r.content)==size:
                                f.seek(0)
                                start = 0
                            elif not (r.status_code==206 and len(r.content)==stop-start+1
                                      and r.headers['Content-Range'].startswith(f'bytes {start}-')):
                                raise ValueError('bad range')
                            f.write(r.content)
                            start += len(r.content)
                            break
                        except requests.RequestException:
                            time.sleep(2**attempt)
                    else:
                        raise RuntimeError('retry limit')
            assert sha(tmp)==spec['sha256']
            tmp.replace(dst)
    fetch(models)


def main():
    root = Path(__file__).resolve().parents[2]
    models = root/'models'
    t = time.monotonic()
    report = dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__)
    weights(models)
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
