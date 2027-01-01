"""Local generation only. No detector calls or selection by outcome."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import monotonic

import ctranslate2
import sentencepiece as spm

from .protocol import LIMITS, packets, digest
from wassermark.meaning_text import words


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Transform:
    """One deterministic pass with explicit, counted length fallbacks."""

    def __init__(self, kind, model, tokenizer, *, workers=1):
        self.kind = kind
        self.t5 = kind == "rut5"
        src, tgt = (("spiece.model",) * 2 if self.t5 else ("source.spm", "target.spm"))
        self.files = {p.name: checksum(p) for p in (
            model / "model.bin", model / "config.json",
            model / "shared_vocabulary.json", tokenizer / src, tokenizer / tgt)}
        config = json.loads((model / "config.json").read_bytes())
        assert not config["add_source_bos"] and not config["add_source_eos"]
        assert config["eos_token"] == "</s>"
        self.src = spm.SentencePieceProcessor(model_file=str(tokenizer / src))
        self.tgt = spm.SentencePieceProcessor(model_file=str(tokenizer / tgt))
        self.net = ctranslate2.Translator(
            str(model), device="cpu", compute_type="int8",
            intra_threads=1, inter_threads=workers,
        )
        self.counts = Counter()

    def __call__(self, sentence):
        parts = sentence.split()
        tokens = self.src.encode(" ".join(parts), out_type=str) + ["</s>"]
        if len(tokens) <= (384 if self.t5 else 510):
            self.counts["calls"] += 1
            result = self.net.translate_batch(
                [tokens], beam_size=1, max_batch_size=1, max_input_length=0,
                max_decoding_length=int(len(tokens)*1.5)+15 if self.t5 else 510,
                return_end_token=True, disable_unk=self.t5,
            )[0].hypotheses[0]
            if result and result[-1] == "</s>":
                out = " ".join(self.tgt.decode(result[:-1]).split())
                if out and (not self.t5 or not words(sentence) or words(out)):
                    self.counts["unknown_output"] += int("<unk>" in result)
                    return out
                self.counts["empty"] += 1
            else:
                self.counts["no_eos"] += 1
        else:
            self.counts["overlength"] += 1
        if len(parts) < (4 if self.t5 else 2):
            self.counts["unchanged_fallback"] += 1
            return sentence
        self.counts["split"] += 1
        mid = len(parts) // 2
        if not self.t5:
            boundaries = [j for j in range(1, len(parts))
                          if parts[j-1].endswith((",", ":", ";", "—"))
                          and len(parts)*.25 <= j <= len(parts)*.75]
            mid = min(boundaries, key=lambda j: abs(j-mid), default=mid)
        return self(" ".join(parts[:mid])) + " " + self(" ".join(parts[mid:]))


def main(study, models, ct2, work):
    work.mkdir(parents=True, exist_ok=True)
    t5 = Transform("rut5", ct2/"rut5-ct2", models/"ru-t5")
    en = Transform("ru-en", ct2/"ru-en-ct2", models/"ru-en")
    ru = Transform("en-ru", work/"en-ru-ct2", models/"en-ru")
    rows = list(packets(study))
    start = monotonic()
    seen = set()
    with (work/"outputs.jsonl").open("x") as stream:
        for scope, limit in LIMITS.items():
            for packet in rows:
                if packet.index >= limit or packet.clean != "ok":
                    continue
                for _, (_, s) in packet.spans(scope):
                    key = digest(s)
                    if key in seen:
                        continue
                    seen.add(key)
                    t = t5(s)
                    x = en(s)
                    y = ru(x)
                    print(json.dumps({"input": key, "rut5": t, "opus": y},
                                     ensure_ascii=False), file=stream, flush=True)
                print(scope, packet.index, packet.writer, len(seen),
                      round(monotonic()-start, 1), flush=True)
    meta = {
        "ctranslate2": ctranslate2.__version__,
        "sentencepiece": spm.__version__,
        "n_inputs": len(seen),
        "sha_outputs": checksum(work/"outputs.jsonl"),
        "models": {net.kind: dict(files=net.files, counts=net.counts)
                   for net in (t5, en, ru)},
    }
    (work/"models.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "models", "ct2", "work"):
        p.add_argument(name, type=Path)
    main(**vars(p.parse_args()))
