"""Greedy EN→RU stress test. Detect with the original keys and readers only."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import process_time

import numpy as np

from research.clock_race.controls import AdjacentRace, KGW
from research.trace_s49.audit import require, tokenizer, digest
from research.trace_s49.cpu import save
from research.live_trial_s55.generate import secret
from research.refine_s68.adapter import Reader as SplitReader, load_common
from research.refine_s68.first import Reader as First
from research.translation_s81.bilingual import load
from wassermark.lexical_pivot import Lexicon, Reader
from wassermark.prose_generate import vocabulary
from wassermark.word_tracks import TrackReader
from wassermark.word_track_race import TrackRace
from wassermark.wordcode import lexical_text
from wassermark.live_translate import _spans, _run
from .audit import packets, GROUPS, read
from .items import ARMS, HERE


def translate(mt, text):
    spans = list(_spans(text))
    parts = [text[i:j] for i,j in spans]
    if not parts:
        return None
    # Keep every delimiter outside the translated phrases. A linguistic failure
    # is a failed attempt. Code, memory or runtime errors should surface.
    from wassermark.live_mark import MarkError
    try:
        converted = _run(mt, parts, lambda *args, **kwargs: False)
    except MarkError:
        return None
    out = text
    for (i,j), body in reversed(list(zip(spans,converted,strict=True))):
        out = out[:i] + body + out[j:]
    return out


def measure(job, text, lex, native, canonical, common):
    key = job["key"]
    sec = secret(key)
    arm = job["arm"]
    variants = {"plain": (*ARMS[1:], "first"), "split": ("split", "first")}.get(arm,(arm,))
    result = {}
    for name in variants:
        if text is None:
            result[name] = dict(values=1.)
            if name in ("clockmark", "kgw"):
                result[name]["normalized"] = 1.
            continue
        if name in ("clockmark", "kgw"):
            reader = KGW(key) if name=="kgw" else AdjacentRace(sec,np.random.default_rng(42))
            result[name] = {view: reader.detect(native.encode(t,add_special_tokens=False).ids)[
                "pairs" if name=="kgw" else "direction"] for view,t in (
                    ("values", text), ("normalized", lexical_text(text)))}
            continue
        if name == "pivot":
            reader = Reader(lex,sec,mode="H")
        elif name == "tracks":
            reader = TrackReader(TrackRace(canonical,sec),mode="rim1",scale=3)
        elif name in ("split", "first"):
            reader = (SplitReader if name == "split" else First)(lex,sec,common)
        else:
            raise ValueError(name)
        result[name] = dict(values=reader.detect(text))
    return result


def run(folder, models, mt_models, tok_path, profile):
    import torch

    torch.set_num_threads(1)
    rows, files = packets(folder,models,profile)
    require(read(HERE / ("audit_"+profile+".json")) == files, "Source mismatch")
    mt = load(mt_models,"en-ru")
    canonical = vocabulary(tok_path)
    lex = Lexicon(canonical)
    native = {s:tokenizer(models,s) for s in GROUPS[profile]}
    common = load_common("en")
    translated = {}
    base = HERE / ("translation_" + profile + ".json")
    scores_path = HERE / ("scores_" + profile + ".json")
    log = read(scores_path)
    for tag,job,row in rows:
        if job["lang"] != "en":
            continue
        t = process_time()
        out = translate(mt, row["text"])
        elapsed = process_time() - t
        measurements = measure(job,out,lex,native[row["model"]],canonical,common)
        require(set(measurements) == set(log[tag]["measures"]), "Missing reader")
        translated[tag] = dict(text=out, source=digest(row["text"].encode()),
                               cpu=elapsed, measures=measurements)
        if len(translated) % 9 == 0:
            print(profile, len(translated), flush=True)
    require(len(translated) == len(GROUPS[profile])*54, "Incomplete translations")
    save(base,translated)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "models", "mt_models", "tok_path"):
        cli.add_argument(name,type=Path)
    cli.add_argument("profile",choices=GROUPS)
    run(**vars(cli.parse_args()))
