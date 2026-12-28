"""Check 7B model metadata, prompt identity and costs with no model weights."""
import argparse
import json
from pathlib import Path

from research.qwen7.pilot import LIMIT, input_rows
from research.qwen7.split import MODELS, skeleton
from research.walsh_clock.r2s import SYSTEM, base, prompt_width


def check(models, data):
    records, expected = {}, None
    questions = input_rows(data)
    for family, name in MODELS.items():
        net, tok, _, stats = skeleton(models/name)
        batch = [base.prompt(tok, q, SYSTEM) for q in questions]
        if expected is not None and batch != expected:
            raise RuntimeError('The two 7B vocabularies gave different prompts')
        expected = batch
        widths = [prompt_width(p, LIMIT, stats['context']) for p in batch]
        n = len(base.prompt(tok, base.WARMUP, SYSTEM))
        if max(widths) != 1216 or n < 64:
            raise RuntimeError('Unexpected 7B prompt budget')
        records[family] = dict(stats, prompt_lengths=list(map(len, batch)), widths=widths, warmup=n,
                               kv_bytes=[b*max(widths) for b in stats['kv_bytes_per_token']])
        del net, tok
    return records


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('models', 'data', 'out'):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    args.out.write_text(json.dumps(check(args.models, args.data), indent=2)+'\n')
