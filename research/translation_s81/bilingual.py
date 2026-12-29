"""S81, one-word proposals and directional sensitivity of frozen Marian models.

Only the writer uses these models. Candidate enumeration never sees a key or payload.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import math
from time import process_time

import torch

from research.rewrite_s78.batch import LETTERS, Filter, allowed_shape
from research.rewrite_s78.source import checksum
from wassermark.encoders import Translator

HERE = Path(__file__).parent
MANIFEST = json.loads((HERE.parent / "semantic_s64/weights.json").read_text())


def load(models, name):
    root = Path(models)/name
    for filename, record in MANIFEST[name]["files"].items():
        if checksum(root / filename) != record["sha256"]:
            raise ValueError(f"Invalid translation file {filename}")
    return Translator(root)


def hellinger(sqrt_anchor, sqrt_other):
    """Sum over positions, no normalization by sequence length."""
    if sqrt_anchor.shape != sqrt_other.shape[-2:]:
        raise ValueError("Unaligned target sequences")
    return .5 * ((sqrt_other - sqrt_anchor)**2).sum(dim=(-1,-2))


def allowed(row, rule):
    if row["b"] < -4:
        return False
    if rule == "B":
        return True
    if rule == "H":
        return row["q"] <= .15
    if rule == "R":
        return row["drop"] >= .10 and row["r"] <= .25
    raise ValueError(rule)


def choose(variants, rule):
    valid = [i for i, row in enumerate(variants) if allowed(row, rule)]
    def order(i):
        row = variants[i]
        key = 0 if rule == "B" else row["q" if rule == "H" else "r"]
        return key, -row["b"], row["new"]
    return min(valid, key=order, default=None)


def pieces(tokenizer, text):
    return tokenizer(text_target=text, add_special_tokens=True)["input_ids"]


def retokenizable(tokenizer, text, original, match, candidate, start, stop):
    new_text = text[:match.start()] + candidate + text[match.end():]
    new_ids = pieces(tokenizer, new_text)
    expected = original[:start] + [tokenizer.convert_tokens_to_ids("▁"+candidate)] + original[stop:]
    return new_text if expected == new_ids else None


def spans(tokenizer, text, original, valid):
    # A standalone token starts with U+2581 in SentencePiece's INTERNAL
    # representation. It is never inserted into a source or output document.
    tokens = tokenizer.spm_target.encode(text, return_type="proto")
    seq = [item.piece for item in tokens.pieces]
    ids = tokenizer.convert_tokens_to_ids(seq) + [tokenizer.eos_token_id]
    if ids != original:
        return
    for word in valid:
        # SentencePiece protobuf offsets count UTF-8 bytes.
        left = len(text[:word.start()].encode())
        right = left + len(word[0].encode())
        cover = [i for i, item in enumerate(tokens.pieces)
                 if item.end > left and item.begin < right]
        if not cover:
            continue
        i, j = min(cover), max(cover)+1
        if not seq[i].startswith("▁") and i > 0 and seq[i-1] == "▁":
            i -= 1
        if "".join(seq[i:j]) == "▁" + word[0]:
            yield word, i, j


def candidates(tokenizer, text, grammar, original, logits, counts):
    matches = [w for w in LETTERS.finditer(text) if grammar.tags(w[0])]
    counts["morph_positions"] += len(matches)
    for m, i, j in spans(tokenizer, text, original, matches):
        counts["matched_positions"] += 1
        orig_tags = grammar.tags(m[0])
        found = []
        for rank, idx in enumerate(logits[i].topk(64).indices.tolist(), 1):
            t = tokenizer.convert_ids_to_tokens(idx)
            if not t.startswith("▁") or not allowed_shape(m[0], t[1:]):
                continue
            word = t[1:]
            counts["shape"] += 1
            if not grammar.tags(word) & orig_tags:
                continue
            counts["compatible"] += 1
            option = retokenizable(tokenizer, text, original, m, word, i, j)
            if option is None:
                continue
            if any(w["new"].replace("ё","е") == word.replace("ё","е") for w in found):
                continue
            found.append(dict(new=word, alt=option, rank=rank))
            if len(found) == 3:
                break
        if found:
            counts["proposed_positions"] += 1
            counts["proposals"] += len(found)
            yield dict(start=m.start(), stop=m.end(), old=m[0], variants=found)


def forced(model, sources, targets):
    """Logits, token ids and exact log likelihood for all non-padding positions."""
    t = model.tokenizer
    x = t(sources, padding=True, return_tensors="pt")
    y = t(text_target=targets, padding=True, return_tensors="pt")
    ids, mask = y["input_ids"], y["attention_mask"]
    if len(sources) != len(targets) or max(ids.shape[1],x["input_ids"].shape[1]) > 512:
        raise ValueError("Incompatible or overlong sentence pair")
    z = torch.full_like(ids, t.pad_token_id)
    z[:,1:] = ids[:,:-1]
    result = model.net(**x, decoder_input_ids=z, use_cache=False).logits
    probs = result.log_softmax(-1)
    ll = probs.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    return probs, ids, (ll * mask).double().sum(-1)


def budget(length):
    return max(1, min(8, 320 // length))


def likelihoods(model, src, options):
    width = max(len(pieces(model.tokenizer, text)) for text in options)
    n = budget(width)
    for start in range(0, len(options), n):
        group = options[start:start+n]
        yield from forced(model, [src] * len(group), group)[-1].tolist()


def shifts(model, src, pivot, options):
    logp, ids, _ = forced(model, [src], [pivot])
    base = (.5*logp[0]).exp()
    del logp
    n = budget(len(ids[0]))
    for start in range(0, len(options), n):
        group = options[start:start+n]
        scores, targets, _ = forced(model, group, [pivot] * len(group))
        if not (ids == targets).all():
            raise ValueError("Inconsistent pivot tokenization")
        yield from hellinger(base, scores.mul_(.5).exp_()).tolist()
        del scores


class Editor:
    def __init__(self, models):
        self.from_ru = load(models, "ru-en")
        self.to_ru = load(models, "en-ru")
        self.grammar = Filter()

    @torch.inference_mode()
    def analyze(self, text):
        t = process_time()
        counts = Counter()
        base = dict(src=text, sites=[], counts=counts)
        if not text.strip() or len(self.from_ru.tokenizer(text)["input_ids"]) > 256:
            return dict(base, skip="input_length")
        pivot = self.from_ru.translate([text], batch_size=1, max_new_tokens=256)[0]
        if not pivot or len(self.from_ru.tokenizer(text_target=pivot)["input_ids"]) >= 255:
            return dict(base, skip="pivot_length")
        logp, ids, ll = forced(self.to_ru, [pivot], [text])
        sites = list(candidates(self.to_ru.tokenizer, text, self.grammar, ids[0].tolist(),
                                logp[0], counts))
        base.update(pivot=pivot, sites=sites)
        del logp
        flat = [row for site in sites for row in site["variants"]]
        if not flat:
            return dict(base, seconds=process_time()-t)
        vals = likelihoods(self.to_ru, pivot, [text] + [r["alt"] for r in flat])
        counts["self_b_error"] = abs(next(vals) - ll.item())
        if counts["self_b_error"] > .01:
            raise ValueError("Inconsistent teacher forcing on original")
        for record, total in zip(flat, vals, strict=True):
            record["b"] = total - ll.item()
        good = [record for record in flat if record["b"] >= -4]
        active = [site for site in sites if any(allowed(r, "B") for r in site["variants"])]
        inputs = [text]
        for s in active:
            drop = (text[:s["start"]] + text[s["stop"]:]).strip()
            if not drop:
                raise ValueError("No context after deletion")
            inputs.append(drop)
        inputs += [r["alt"] for r in good]
        delta = shifts(self.from_ru, text, pivot, inputs)
        counts["self_q"] = next(delta)
        if counts["self_q"] > 1e-5:
            raise ValueError("Nonzero shift on unchanged text")
        for site in active:
            site["drop"] = next(delta)
        for record, q in zip(good, delta, strict=True):
            record["q"] = q
        for site in sites:
            for r in site["variants"]:
                if "q" in r:
                    r["drop"] = site["drop"]
                    r["r"] = r["q"] / max(.02, r["drop"])
                    if not math.isfinite(r["r"]):
                        raise ValueError("Nonfinite shift")
            site["best"] = {name: choose(site["variants"], name) for name in "BHR"}
            for name, i in site["best"].items():
                if i is not None:
                    counts[name] += 1
        return dict(base, seconds=process_time()-t)
