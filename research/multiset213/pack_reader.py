"""Build a deterministic, model-free S213 reader for exactly one format."""

import argparse
from inspect import getsource
from pathlib import Path

from scripts.pack_native import write, zip_into
from wassermark.meaning_ladder import EVENTS
from wassermark.meaning_rank import features, shape
from wassermark.meaning_text import END_RE, SEED, WORD_RE

from .codec import PROFILES
from .triple import SUFFIX, T

FORMATS = {p.name: p for p in (*PROFILES, T)}


def parameters(p):
    # The prefix is a public protocol constant shared with S205's Ranked.
    # Its concatenation follows Ranked, Skeleton, _Profile and _digest.
    clean = p.guard if p.level0 else p.guard + p.a
    masks = [(1 << bits) - 1 for bits in (clean, p.guard + p.a, p.checks)]
    if p == T:
        masks.append(masks[-1] | SUFFIX)
    used = (1 << (p.checks + 16 + (2 if p == T else 0))) - 1
    return dict(
        name=p.name,
        words=WORD_RE.pattern,
        separators=END_RE.pattern,
        prefix=SEED + b"/dimension201/latent-classes/v1/sentence\0",
        events=tuple(sorted(EVENTS)),
        columns=tuple(x & used for x in p.columns[:p.q]),
        shift=p.shift & used,
        checks=p.checks,
        masks=tuple(masks),
    )


def archive(profile):
    public = parameters(FORMATS[profile])
    supplied = "\n\n".join((getsource(shape), getsource(features), f"PUBLIC = {public!r}\n"))
    return zip_into({
        "__main__.py": Path(__file__).with_name("receiver.py").read_bytes(),
        "profile213.py": supplied.encode(),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=FORMATS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix != ".pyz" or args.output.exists():
        parser.error("Choose a new .pyz filename.")
    write(args.output, archive(args.profile))
