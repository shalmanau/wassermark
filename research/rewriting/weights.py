"""Public T5 paraphrasers. Cache exactly the files listed in weights.json."""
import argparse
import hashlib
import json
from pathlib import Path
import requests

MODELS = {
    'paws-t5': ('Vamsi/T5_Paraphrase_Paws', '0cdb80ebd842247aad0359d91d953a9c6f651a93'),
    'ru-t5': ('cointegrated/rut5-base-paraphraser', '9577830daa0775b14330b110a30376f5988ecd4f'),
}
FILES = ('config.json', 'tokenizer_config.json', 'special_tokens_map.json', 'spiece.model', 'model.safetensors')
MANIFEST = Path(__file__).with_name('weights.json')


def sha(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fetch(root, *, record=False):
    if record and MANIFEST.exists():
        raise FileExistsError('refusing to overwrite the pin')
    pins = {} if record else json.loads(MANIFEST.read_bytes())
    for name, (repo, rev) in MODELS.items():
        dest = root/name
        dest.mkdir(exist_ok=True, parents=True)
        if record:
            raw = requests.get(f'https://huggingface.co/api/models/{repo}/revision/{rev}',
                              params={'blobs':'true'}, timeout=20)
            raw.raise_for_status()
            info = raw.json()
            assert info['sha'] == rev and info['cardData']['license'] == 'mit'
            by_name = {s['rfilename']:s for s in info['siblings']}
            pins[name] = dict(repo=repo, revision=rev, files={})
        if (repo, rev) != (pins[name]['repo'], pins[name]['revision']):
            raise ValueError('wrong revision')
        for file in FILES:
            path = dest/file
            if record:
                row = by_name[file]
                expected = row.get('lfs',{}).get('sha256')
                size = row['size']
            else:
                meta = pins[name]['files'][file]
                expected, size = meta['sha256'], meta['bytes']
            if not path.exists():
                tmp = path.with_suffix(path.suffix+'.partial')
                url = f'https://huggingface.co/{repo}/resolve/{rev}/{file}'
                with requests.get(url, stream=True, timeout=(15, 120)) as data:
                    data.raise_for_status()
                    with tmp.open('wb') as out:
                        for chunk in data.iter_content(2**20):
                            out.write(chunk)
                if tmp.stat().st_size != size or expected and sha(tmp) != expected:
                    raise ValueError('invalid downloaded file')
                tmp.replace(path)
            digest = sha(path)
            if path.stat().st_size != size or expected and digest != expected:
                raise ValueError('bad cached file')
            print(name, file, size, digest[:12], flush=True)
            pins[name]['files'][file] = dict(bytes=size, sha256=digest)
    if record:
        MANIFEST.write_text(json.dumps(pins,indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--record',action='store_true')
    fetch(**vars(p.parse_args()))
