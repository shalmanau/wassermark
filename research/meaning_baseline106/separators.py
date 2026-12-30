"""Exploratory S106-U test of retaining original separators on the sender side."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import resource
import time

from .runner import (MODEL_SHA, WORD_RE, attacks, binary, digest, documents, result, save, spans,
                     upstream, verify)


def restore(source, rendered):
    original = re.split(r"([^\W_]+)", source)
    words = WORD_RE.findall(rendered)
    if len(original[1::2]) != len(words):
        return rendered, False
    original[1::2] = words
    return "".join(original), True


def separators(text):
    return Counter(c for c in WORD_RE.sub("", text) if not c.isspace())


def measure(reader, source, rendered, *, prefix):
    recovered, compatible = restore(source, rendered)
    missing = separators(source) - separators(rendered)
    extra = separators(rendered) - separators(source)
    unk = {}
    tok = reader._tokenizer
    for char in missing:
        ids = tok.encode(char, add_special_tokens=False)
        unk[char] = ids == [tok.unk_token_id]
    data = dict(compatible=compatible, changed=recovered != rendered, output=digest(recovered),
                missing=missing, extra=extra, unknown=unk, rx=result(reader, recovered, binary("h")))
    if prefix and data["changed"] and data["rx"]["status"] == "ok":
        data["attacks"] = attacks(reader, recovered, dict(edits=spans(source, recovered)), False)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "bert", "sources", "private", "run", "report"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    start, cpu = time.perf_counter(), time.process_time()
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for name, expected in MODEL_SHA.items():
        verify(args.bert / name, expected)
    reader = upstream(args.checkout)(str(args.bert))
    rows = []
    main_run = json.loads(args.run.read_bytes())["rows"]
    for (_, meta, source), main_row in zip(documents(args.sources), main_run, strict=True):
        if main_row["source"] != meta["sha256"]:
            raise ValueError("Wrong main report")
        private = json.loads((args.private / (meta["id"]+".json")).read_bytes())
        row = dict(id=meta["id"])
        for mode in ("prefix", "full"):
            if digest(private[mode]) != main_row[mode]["output"]:
                raise ValueError("Different text from main run")
            row[mode] = measure(reader, source, private[mode], prefix=mode == "prefix")
        n = main_row["prefix"]["tx"]["words"]
        row["shared_words"] = (WORD_RE.findall(private["prefix"]) ==
                               WORD_RE.findall(private["full"])[:n] + WORD_RE.findall(source)[n:])
        rows.append(row)
        print(meta["id"], row["prefix"]["rx"]["status"], flush=True)
    save(args.report, dict(rows=rows, seconds=time.perf_counter()-start, cpu=time.process_time()-cpu,
                           max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == "__main__":
    main()
