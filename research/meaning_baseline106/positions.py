"""Attribute existing h substitutions to payload and padding using upstream logs."""
from __future__ import annotations

import argparse
from ast import literal_eval
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import resource
import time

from .runner import (MODEL_SHA, PARAMS, WORD_RE, binary, digest, documents, save, segments,
                     typography, upstream, verify)


def examine(sender, text, primary):
    start, end, size = next(segments(text, sender._tokenizer))
    if primary["tx"]["sizes"] != [size]:
        raise ValueError("This diagnostic requires a single block")
    source = text[start:end]
    log = io.StringIO()
    with redirect_stdout(log):
        result = sender(source, binary("h"), **PARAMS)
    out = text[:start] + typography(source, result["stego_text"]) + text[end:]
    if digest(out) != primary["output"]:
        raise ValueError("Different text from main run")
    before, after = WORD_RE.findall(text), WORD_RE.findall(out)
    tok = sender._tokenizer
    ids = tok([source], return_tensors="pt").input_ids[0]
    masks = sender._mask(ids.clone(), PARAMS["mask_interval"])
    lines = iter(log.getvalue().splitlines())
    records = []
    changes = bits = 0
    for pos, masked in enumerate(masks.tolist()):
        if masked != tok.mask_token_id:
            continue
        candidates = literal_eval(next(lines))
        if len(candidates) < 2:
            continue
        action, token_id, chosen = next(lines).split(" ", 2)
        original = tok.convert_ids_to_tokens(ids[pos].item())
        new = tok.convert_ids_to_tokens(int(token_id))
        if action != "replace" or literal_eval(chosen) != [new] or new not in candidates:
            raise ValueError("Unexpected upstream log")
        width = len(candidates).bit_length() - 1
        edit = None
        if original != new:
            edit = changes
            a, b, c, d = primary["edits"][edit]
            if before[a:b] != [original] or after[c:d] != [new]:
                raise ValueError(f"Different substitution in edit {edit}")
            changes += 1
        records.append(dict(candidates=len(candidates), edit=edit))
        bits += width
    if next(lines, None) is not None or changes != len(primary["edits"]):
        raise ValueError("Changes do not match main run")
    if ([bits] != primary["tx"]["capacity"]
            or result["encoded_message"] != binary("h").ljust(bits, "0")):
        raise ValueError("Different bit count or payload from main run")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "bert", "sources", "run", "report"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    start, cpu = time.perf_counter(), time.process_time()
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for name, expected in MODEL_SHA.items():
        verify(args.bert / name, expected)
    sender = upstream(args.checkout)(str(args.bert))
    rows = []
    main_run = json.loads(args.run.read_bytes())["rows"]
    for (_, meta, source), row in zip(documents(args.sources), main_run, strict=True):
        if row["source"] != meta["sha256"]:
            raise ValueError("Different main report")
        rows.append(dict(id=meta["id"], slots=examine(sender, source, row["prefix"])))
        print(meta["id"], len(rows[-1]["slots"]), flush=True)
    save(args.report, dict(rows=rows, seconds=time.perf_counter()-start, cpu=time.process_time()-cpu,
                           max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == "__main__":
    main()
