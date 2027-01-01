"""Exploratory punctuation-only control. See PUNCTUATION.md."""

import argparse
from dataclasses import replace
from pathlib import Path
import re

from wassermark.meaning_text import _pieces, words

from .evaluate import READERS, verdict, write_csv
from .protocol import CHANNELS, digest, packets
from .review import assemble, load_outputs, replacements

ABBREVIATION = re.compile(r"(?<!\w)(?:г\.|н\.\s*э\.)(?!\w)", re.IGNORECASE)


def substitute(t):
    return ABBREVIATION.sub(lambda m: m[0].replace(".", " "), t)


def probe(study, work):
    outputs = load_outputs(work)
    for row in packets(study):
        if row.clean != "ok":
            continue
        reader = READERS[row.writer]
        for channel in CHANNELS:
            (s,) = replacements(row, "local", channel, outputs)
            revised = substitute(s.after)
            if revised == s.after:
                continue
            t = assemble(row.text, [s])
            u = assemble(row.text, [replace(s, after=revised)])
            assert u != t and words(t) == words(u)
            baseline, mode = verdict(reader(t), row.payload())
            alternative, other = verdict(reader(u), row.payload())
            yield dict(
                index=row.index, writer=row.writer, channel=channel, mode=row.mode,
                original_groups=_pieces(row.text).n, model_groups=_pieces(t).n,
                control_groups=_pieces(u).n, baseline=baseline, baseline_mode=mode,
                control=alternative, control_mode=other,
                dots=t.count(".") - u.count("."),
                model_sha=digest(t), control_sha=digest(u),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "work", "dest"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    write_csv(args.dest, list(probe(args.study, args.work)))
