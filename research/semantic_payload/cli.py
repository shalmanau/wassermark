"""Research-only S6c / S6f teaching example with explicit, verified failure."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

from wassermark.minilm import MiniLM
from .aliases import book, choices, fast_board, index
from .alias_prepare import candidate_texts, evaluate, grids_for, Memo
from .reader import costs, Evidence


@dataclass(frozen=True)
class Result:
    accepted: bool
    value: int | None = None
    pvalue: float | None = None
    text: str | None = None


class TeachingExample:
    """A fixed classroom question. Use the same public test parameters at both ends."""

    def __init__(self, encoder, *, seed, bits, alpha):
        if bits not in (8, 16) or alpha not in (.01, .001):
            raise ValueError('expected 8 or 16 bits and a 1% or 0.1% level')
        self.seed = seed
        self.bits = bits
        self.alpha = alpha
        self.reader = Evidence(Memo(encoder))

    def read(self, text):
        observation = self.reader.read(text)
        if not observation['valid']:
            return Result(False)
        grid = fast_board(costs(observation['semantic']))
        hit = index(self.seed, self.bits).read(grid, self.alpha)
        if hit is None:
            return Result(False)
        return Result(True, hit.message, hit.pvalue)

    def write(self, value):
        if type(value) is not int or not 0 <= value < 2**self.bits:
            raise ValueError('value does not fit configured width')
        plans = book(self.seed, self.bits).own(value)
        if self.bits == 16:
            from .confirm_prepare import author
            texts, _, slot, _ = author(self.reader, plans)
            text = texts[slot]
        else:
            source = candidate_texts(plans)
            grids = grids_for(evaluate(source, self.reader))
            slot = choices(plans, [grids['A'], grids['B']])['Pair8']
            text = source['A'][slot]
        # Exactly one verified issue attempt, with no adaptive reselection.
        checked = self.read(text)
        if not checked.accepted or checked.value != value:
            return Result(False)
        return Result(True, value, checked.pvalue, text)


def execute(args, instance):
    if args.action == 'write':
        return instance.write(args.value)
    text = sys.stdin.read() if args.input == '-' else Path(args.input).read_text(encoding='utf-8')
    return instance.read(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        'Public research seeds provide repeatable examples only. This experiment '
        'does not provide confidentiality, authentication or an arbitrary chat channel. '
        'The 16-bit A8 option is limited to one classroom template. Rewriting in '
        'a different style caused 5 failures in 12 tests. Use only one preset width.'))
    parser.add_argument('action', choices=('write','read'))
    parser.add_argument('--bits', type=int, choices=(8, 16), default=8)
    parser.add_argument('--seed', type=int, required=True, help='public nonnegative test seed')
    parser.add_argument('--model', type=Path, required=True, help='local pinned MiniLM directory')
    parser.add_argument('--alpha', type=float, choices=(.01, .001), default=.01)
    parser.add_argument('--value', type=int, help='integer for write')
    parser.add_argument('--input', help='UTF-8 file or - for stdin when reading')
    parser.add_argument('--json', action='store_true', help='include the decision and p-value')
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error('seed must be nonnegative')
    if args.action == 'write':
        if args.value is None or not 0 <= args.value < 2**args.bits or args.input is not None:
            parser.error('write needs a valid --value and no --input')
    else:
        if args.value is not None:
            parser.error('read does not accept a known --value')
        args.input = args.input or '-'
    program = TeachingExample(MiniLM(args.model), seed=args.seed, bits=args.bits, alpha=args.alpha)
    result = execute(args, program)
    if args.json:
        print(json.dumps(asdict(result), ensure_ascii=False))
    elif not result.accepted:
        print('No verified message. No text or number was issued.', file=sys.stderr)
    elif args.action == 'write':
        print(result.text)
    else:
        print(result.value)
    return 0 if result.accepted else 3


if __name__ == '__main__':
    raise SystemExit(main())
