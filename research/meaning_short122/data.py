"""Reproduce the corpus and editor baseline for S122. No private test inputs."""
import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import resource
import time

from wassermark.meaning_editor import Editor, allowed, sentences
from wassermark.meaning_text import Edit, SEED, WIDTH, _Profile, _pieces, _options
from wassermark.meaning_select import capacity

S84 = "d53e92f41a26ff8cd63d73cbdd3d7e1db2541a4104bdd99397a57e4d76b055c5"
S84_R2 = "c5faa4d0dbd1385d5d6ba02ecb69a13d4b608a05fb0254cd28e61d7ba37a8d0d"
DEV = "e013f3be4f43672fe7396d8f5cc9946220e98e20acee2c332cb55a09254324c1"
NONBIO = {"wiki-4463076", "wiki-4463106"}


@dataclass(frozen=True)
class Document:
    name: str
    domain: str
    text: str
    units: tuple

    @property
    def words(self):
        return len(self.text.split())


def documents(paths):
    for path in paths:
        raw = path.read_bytes()
        digest = sha256(raw).hexdigest()
        if digest not in (S84, S84_R2, DEV):
            raise ValueError(f"Unknown input: {path}")
        for doc in json.loads(raw):
            name = doc["id"]
            if digest == DEV:
                if name in NONBIO:
                    yield Document(name, "dev", doc["text"], tuple(sentences(doc["text"])))
            elif name.startswith("ru-"):
                units = []
                offset = 0
                lines = doc["sentences" if digest==S84 else "source"]
                for s in lines:
                    units.append((offset, s))
                    offset += len(s) + 1
                yield Document(name, "news" if digest==S84 else "repeat", "\n".join(lines), tuple(units))


def intervals(text, edits):
    p = _pieces(text)
    opts, _ = _options(p, _Profile(p, False, SEED), edits, WIDTH)
    return opts


def metrics(text, edits):
    """Include the one-word conflict margin of the compact reader."""
    opts = intervals(text, edits)
    end, n = 0, 0
    for o in sorted(opts, key=lambda x: (x.end, x.start)):
        if o.start >= end:
            n += 1
            end = o.end
    return len(opts), n, capacity(opts)


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def baseline(docs, models, output, *, style=False):
    editor = Editor(models, threads=1)
    records = {}
    start = time.process_time()
    for doc in docs:
        quick = list(editor.fast_edits(doc.text, float("inf")))
        opts = {"style":True} if style else {}
        detailed = editor.inspect(doc.text, deadline=float("inf"), include_grammar=False, practical=True, **opts)
        if style:
            from wassermark.meaning_style import surface, contextual
            quick = surface(doc.text,quick)
            try:
                edits = quick + contextual(doc.text,detailed,editor.load())
            finally:
                editor.load().graph.parse.cache_clear()
        else:
            edits = quick + [e for row in detailed if (e := allowed(row)) is not None]
        stats = metrics(doc.text, edits)
        records[doc.name] = dict(text_hash=sha256(doc.text.encode()).hexdigest(),
                                 edits=[asdict(e) for e in edits])
        dump(output, records)
        print(doc.name, doc.words, len(quick), len(edits), stats,
              round(time.process_time()-start, 2), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              flush=True)


def previous(doc, table):
    row = table[doc.name]
    if row["text_hash"] != sha256(doc.text.encode()).hexdigest():
        raise ValueError("Mismatch between editor and candidate inputs")
    return [Edit(**e) for e in row["edits"]]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--style", action="store_true")
    args = p.parse_args()
    baseline(documents(args.inputs), args.models, args.output, style=args.style)
