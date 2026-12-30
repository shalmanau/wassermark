"""Read one complete visible text from stdin. No graph or article files required."""
import argparse
from contextlib import redirect_stdout
from pathlib import Path
import sys

from research.meaning_joint.codec import admissible, words
from wassermark.abstract_code import split
from .segments import quoted
from .reader import LIMIT, ALL_MODES, PivotReader
from .translations import Translations, configure


def read_one(text, models, mode, seed, bits, limit=LIMIT, parse=split):
    if not admissible(words(text)):
        return None
    translations = Translations(models)
    with redirect_stdout(sys.stderr):
        translations.prime([text], 0 if mode=='pivot' else limit, 'input', parse=parse)
    reader = PivotReader(translations.canonical(limit,parse), mode, seed, bits)
    return reader(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', required=True, type=Path)
    parser.add_argument('--mode', required=True, choices=ALL_MODES)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--bits', required=True, choices=[4,8], type=int)
    parser.add_argument('--limit', default=LIMIT, type=int)
    parser.add_argument('--spaced-quotes', action='store_true')
    args = parser.parse_args()
    configure()
    answer = read_one(sys.stdin.read(), args.models, args.mode, args.seed, args.bits, args.limit,
                      quoted if args.spaced_quotes else split)
    print('null' if answer is None else answer)
