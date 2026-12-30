"""Out-of-family target language control. EN→DE, or RU→EN→DE."""
import argparse
import json
from pathlib import Path
import time

from wassermark.encoders import Translator, batches


def main():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('cache', type=Path)
    args = parser.parse_args()
    start, cpu = time.perf_counter(), time.process_time()
    model = Translator(args.model)
    for lang in ('ru', 'en'):
        path = args.cache / f'{lang}-de.json'
        if path.exists():
            continue
        direct = json.loads((args.cache / f'{lang}-mt.json').read_text())['data']
        source = list(dict.fromkeys(direct.values() if lang == 'ru' else direct.keys()))
        output = {}
        for _, group in batches(source, 12):
            values = model.translate(group, batch_size=12, max_new_tokens=160)
            output.update(zip(group, values, strict=True))
            print('de', lang, len(output), round(time.perf_counter()-start, 2), flush=True)
        record = dict(data=output, missing=len(source), seconds=time.perf_counter()-start,
                      cpu_seconds=time.process_time()-cpu)
        path.write_text(json.dumps(record, ensure_ascii=False))
        start, cpu = time.perf_counter(), time.process_time()


if __name__ == '__main__':
    main()
