"""S63-A. Separate masked context, sampling chronology, EOS and local duplicate risk."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import re

from tokenizers import Tokenizer
import numpy as np

from research.trace_s49.audit import check_text, verify_rows
from research.trace_s49.steps import PAD, END

HERE = Path(__file__).parent
SOURCE = HERE.parent / "trace_s49"
TOKENIZER = "cb2105b66192c5a532e2a098dc899df86eca233b4faa48461211e4312c8b3568"
TEMPLATE = "44d5f08f3f72b837eaad09f13a54c1f9f4eb58d75240334548b7fd52a5437fa5"
ITEM = re.compile(r"(?m)^[ \t]*(?:[-*+] |\d+[.)] |#{1,6} |\*\*[^*\n]{1,60}\*\*:?)")


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def jobs():
    return [j for j in map(json.loads,(SOURCE/'questions.jsonl').read_bytes().splitlines())
            if j["lang"] == 'en' and j["style"] == "existing"]


def load_tokenizer(path):
    if digest(path/'tokenizer.json') != TOKENIZER:
        raise ValueError("unexpected Fast tokenizer")
    # HF metadata snapshot includes the literal pinned chat template.
    source = json.loads((path/'modelinfo.json').read_bytes())
    template = source['config']['chat_template_jinja']
    if not isinstance(template, str) or hashlib.sha256(template.encode()).hexdigest() != TEMPLATE:
        raise ValueError("unexpected Fast template")
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    exact = ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True).from_string(template)
    tok = Tokenizer.from_file(str(path/'tokenizer.json'))
    for job in jobs():
        messages = [{"role":"system", "content":job["system"]}, {"role":"user", "content":job["prompt"]}]
        actual = exact.render(messages=messages, add_generation_prompt=True)
        reference = (f"<|im_start|>system\n{job['system']}<|im_end|>\n"
                     f"<|im_start|>user\n{job['prompt']}<|im_end|>\n<|im_start|>assistant\n")
        if reference != actual:
            raise ValueError("template mismatch")
    return tok


def collision(p, q):
    """Independent risk and minimum risk of equal labels, ignoring unlabelled mass."""
    joint = sum(p[x]*q[x] for x in p.keys() & q.keys())
    minimum = max([0.] + [p[x]+q[x]-1 for x in p.keys() & q.keys()])
    if not -1e-12 <= minimum <= joint+1e-12 <= 1+2e-12:
        raise ValueError("invalid candidate mass")
    return joint, minimum


def lexical_mass(step, word):
    prob = Counter()
    for token,p in zip(step.options,step.prob,strict=True):
        if (key:=word(token)) is not None:
            prob[key] += float(p)
    return prob


def timeline(tok, visible):
    """Map ASCII word spans to byte-BPE token ranges, including split UTF-8 bytes."""
    ids = [s.token for s in visible]
    raw = tok.decode(ids,skip_special_tokens=False).encode()
    ends = list(itertools.accumulate(len(tok.id_to_token(t)) for t in ids))
    if (ends[-1] if ends else 0) != len(raw):
        raise ValueError("unsafe UTF-8 offset mapping")
    words = list(re.finditer(rb'[A-Za-z]+',raw))
    terms = [m.group().lower() for m in words]
    doubles, ngrams = [], {}
    for i,w in enumerate(words):
        if i and terms[i-1] == terms[i] and raw[words[i-1].end():w.start()].isspace():
            l = bisect_right(ends,words[i-1].end()-1)
            r = bisect_right(ends,w.start())
            first = bisect_right(ends,words[i-1].start())
            same = visible[l].forward == visible[r].forward
            unseen = max(s.forward for s in visible[first:l+1]) >= visible[r].forward
            doubles.append(dict(word=terms[i].decode(),left=l,right=r,
                                same=same, unseen=unseen, exceptional=terms[i] in (b"had",b"that"),
                                left_p=float(visible[l].prob[visible[l].selected]),
                                right_p=float(visible[r].prob[visible[r].selected])))
        if i + 4 <= len(words):
            key = tuple(terms[i:i+4])
            ngrams.setdefault(key,[]).append(bisect_right(ends,w.start()))
    distances = [b-a for locations in ngrams.values() for a,b in zip(locations,locations[1:])]
    return len(words), doubles, distances


def row(tok, item, seq, confidence, marks, word):
    out = Counter(texts=1, tokens=item["tokens"], decisions=item["decisions"],
                  forwards=item["forwards"], capped=int(item["capped"]), listed=int(bool(ITEM.search(item["text"]))))
    groups = defaultdict(list)
    for s,c in zip(seq,confidence,strict=True):
        groups[s.forward].append((s,float(c)))
    for group in groups.values():
        first, c = group[0]
        if len(group) > 1:
            out["parallel_calls"] += 1
            if c <= .90 and c < max(other for _,other in group[1:]):
                out["forced_low_with_high"] += 1
                out["forced_low_nonmodal"] += int(first.selected != 0)
    visible = sorted((s for s in seq if s.visible),key=lambda s:s.slot)
    n = len(visible)
    if n < 320:
        stop, = [s for s in seq if s.slot==n]
        out["pad" if stop.token==PAD else "end"] += 1
        out["stop_before_gap"] += int(not stop.ready)
        out["stop_with_masked_prefix"] += int(any(s.forward >= stop.forward for s in visible))
        out["beyond_end"] += len(seq)-n-1
    maxf=0
    collisions=[]
    for i,s in enumerate(visible):
        if i != s.slot:
            raise ValueError("non-contiguous output")
        out["masked_at_call"] += int(s.forward<=maxf)
        out["masked_at_draw"] += int(not s.ready)
        if not s.ready and s.forward>maxf:
            raise ValueError("chronology mismatch")
        if i and visible[i-1].forward>=s.forward:
            out["masked_neighbor"] += 1
            if visible[i-1].forward == s.forward:
                out["same_neighbor"] += 1
                a,b=collision(lexical_mass(visible[i-1],word),lexical_mass(s,word))
                out["independent"] += a
                out["minimum"] += b
                out["removable"] += a-b
                out["postpone"] += int(b>.01)
                if a>.01:
                    collisions.append(dict(pair=[i-1,i],independent=a,minimum=b))
        if (item['prompt_tokens']+s.slot) % 32 == 0:
            out["boundaries"] += 1
            out["boundary_nonmodal"] += int(s.selected!=0)
        out["nonmodal"] += int(s.selected!=0)
        maxf=max(maxf,s.forward)
    out["words"],doubles,distances = timeline(tok,visible)
    clean = [d for d in doubles if not d["exceptional"]]
    out["double_raw"] = len(doubles)
    out["double"] = len(clean)
    out["texts_double"] = int(bool(clean))
    out["double_unseen"] = sum(d["unseen"] for d in clean)
    out["double_same"] = sum(d["same"] for d in clean)
    out["repeated4"] = len(distances)
    out["texts4"] = int(bool(distances))
    out["distant4"] = sum(d>=8 for d in distances)
    out["texts_distant4"] = int(any(d>=8 for d in distances))
    out["errorfree"] = int(all(z=="11111" for z in marks))
    for k,name in enumerate("CFLER"):
        good = all(z[k]=='1' for z in marks)
        out["failure_"+name] = int(not good)
        if not good:
            if name == 'F':
                out["F_no_double"] = int(not clean)
            if name == 'E':
                out["E_at_cap" if item["capped"] else "E_at_stop"] += 1
            if name == 'L':
                out["L_listed"] = out["listed"]
            if name == 'R':
                out["R_no_double"] = int(not clean)
    return dict(id=item['id'],marks=marks,counts=dict(out),duplicates=doubles,
                distances=distances,collisions=collisions)


def archive(root, model_path):
    tok = load_tokenizer(model_path)

    @lru_cache(maxsize=180000)
    def word(t):
        label = tok.id_to_token(t)
        return label[1:].lower() if re.fullmatch("Ġ[A-Za-z]+",label) else None

    results = {}
    for series,family,base,label in (
            ("paired","ar",root/"paired/profile","AR7"),
            ("paired","fast",root/"paired/profile","Fast7"),
            ("fastcpu","fast",root/"fastcpu","Fast1.5")):
        audit = json.loads((SOURCE/f"audit_{series}.json").read_bytes())
        grades = json.loads((SOURCE/f"quality_{series}.json").read_bytes())
        files = audit["files"]
        file = base / f'{family}.jsonl'
        if digest(file) != files[file.name]:
            raise ValueError("unexpected answer file")
        items, total = [], Counter()
        for job,item in zip(jobs(),map(json.loads,file.read_bytes().splitlines()),strict=True):
            check_text(tok,item,job)
            path = base/item["file"]
            if digest(path) != files[path.name] or item["model"]!=family:
                raise ValueError("unexpected trace or model")
            marks = [grades[p]["rows"][path.stem]["marks"] for p in ("1","2")]
            with np.load(path,allow_pickle=False) as data:
                seq = verify_rows(data,item)
                one = row(tok,item,seq,data["confidence"],marks,word)
            total.update(one['counts'])
            items.append(one)
        if len(items)!=12:
            raise ValueError("need exactly twelve prompts")
        results[label] = dict(totals=dict(total),rows=items)
    return results


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("s49",type=Path)
    cli.add_argument("model",type=Path)
    cli.add_argument("--out",type=Path,default=HERE/"archive.json")
    args = cli.parse_args()
    data=archive(args.s49,args.model)
    args.out.write_text(json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
    for label,group in data.items():
        print(label,json.dumps(group["totals"],ensure_ascii=False))
