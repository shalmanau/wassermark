"""S55 text-only evaluation and anonymised review packets for actual outputs."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np

from research.trace_s49.cpu import save
from research.trace_s49.audit import tokenizer
from research.word_pivots.controls import calibrated, HALF
from wassermark.lexical_pivot import Lexicon, Reader
from wassermark.prose_generate import vocabulary
from wassermark.word_tracks import TrackReader
from wassermark.word_track_race import TrackRace
from wassermark.wordcode import lexical_text, words
from .generate import secret, FAST
from .workload import HERE, KEYS, STAGES, jobs, sha


def read(path):
    return json.loads(path.read_text())


def packet(root, model, stage):
    folder = root/model/stage
    meta = read(folder/"run.json")
    lang = "ru" if model == "ar4" else "en"
    queue = list(jobs(lang,stage))
    if (meta["workload"]!=sha() or meta["model"]!=model or meta["lang"]!=lang
            or meta["stage"]!=stage or meta.get("n")!=len(queue)):
        raise ValueError("incomplete or incompatible run")
    for item in queue:
        tag = f"{item['id']:02d}-{item['arm']}"
        row = read(folder/(tag+".json"))
        if any(row[k]!=v for k,v in item.items() if k not in ("system","prompt")):
            raise ValueError("metadata differs")
        if (row["tokens"]!=len(row["ids"]) or row["capped"]!=(row["tokens"]==meta["limit"])
                or row["decisions"]<row["tokens"] or row["model"]!=model):
            raise ValueError("timing/length fields differ")
        yield tag,item,row


def shuffle(rows, profile, reviewer):
    rows = sorted(rows, key=lambda x:x[0])
    random.Random("S55-v1-"+profile+f"-{reviewer}").shuffle(rows)
    return rows


def review(rows, dest, profile, *, join=False, target=HERE, extra=""):
    data = {}
    rules = (HERE.parent/"trace_s49/BLIND.md").read_text().split("Для каждого номера независимо")[1]
    rubric = ("# S55 · Чтение ответов\n\nОцените каждый ответ отдельно. Вопрос, справка, если она дана, "
              "и текст ответа — всё, что нужно. Условия генерации скрыты. "
              "Игнорируйте повторные появления заданий. Не смотрите чужие пакеты.\n\n"
              "Для каждого номера независимо"+rules)
    if extra:
        rubric = rubric.replace("S55 ·", "S60 ·") + "\n" + extra + "\n"
    for i in [1,2]:
        base = dest/profile/str(i)
        items = shuffle(rows,profile,i)
        if not join:
            base.mkdir(parents=True,exist_ok=False)
            (base/"RULES.md").write_text(rubric)
            for j,(_,job,row) in enumerate(items):
                with (base/f"q{1+j//6:02d}.md").open("a") as f:
                    f.write(f"### {j+1:02d}\n{job['prompt']}\n\n{row['text']}\n\n")
        else:
            path = base/"ratings.txt"
            mapping = {}
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                num,marks,*reason = line.strip().split(maxsplit=2)
                if (len(marks)!=5 or set(marks)-set('01') or ('0' in marks and not reason)
                        or not 1<=int(num)<=len(items)):
                    raise ValueError("invalid review "+num)
                tag=items[int(num)-1][0]
                if tag in mapping:
                    raise ValueError("duplicate "+num)
                mapping[tag] = dict(marks=marks, reason=reason[0] if reason else "")
            if len(mapping)!=len(items):
                raise ValueError("incomplete review")
            data[str(i)] = dict(rows=mapping,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if join:
        save(target/("quality_"+profile+".json"),data)
    print(profile,len(rows),"joined" if join else "ready for both readers")


def score(rows, models, tok_path, *, native=None):
    from tokenizers import Tokenizer
    from research.clock_race.controls import AdjacentRace, KGW
    from research.word_boundary.score import variations
    lang,model = rows[0][1]["lang"],rows[0][2]["model"]
    tok = vocabulary(tok_path)
    if native is None:
        native = tokenizer(models,"ar4") if model=="ar4" else Tokenizer.from_file(str(models/FAST/"tokenizer.json"))
    lex = Lexicon(tok)
    refs = {}
    with np.load(HERE.parent/"word_pivots"/(lang+"_controls.npz")) as data:
        for i,k in enumerate(KEYS[lang]):
            refs[k] = [arr[:HALF[lang],1,i] for arr in data.values()]
    prof = {}
    for tag,job,row in rows:
        text = row["text"]
        decoded = native.decode(row["ids"],skip_special_tokens=False).strip()
        from wassermark.qwen25 import chat_text
        prompt = chat_text(job["prompt"], job["system"])
        if row["prompt_tokens"]!=len(native.encode(prompt,add_special_tokens=False).ids):
            raise ValueError("unexpected template or input length")
        assert decoded.rstrip('\ufffd')==text and row["partial"]==decoded.endswith('\ufffd')
        edits = variations(text,lang)
        key = job["key"]
        s = secret(key)
        measures = {}
        for arm in (("pivot","tracks","kgw","clockmark") if job["arm"]=="plain" else [job["arm"]]):
            if arm=="pivot":
                reader = Reader(lex,s,mode="H")
            elif arm=="tracks":
                reader = TrackReader(TrackRace(tok,s),mode="rim1",scale=3)
            else:
                reader = KGW(key) if arm=="kgw" else AdjacentRace(s,np.random.default_rng(42))
            start = time.process_time()
            if arm in ("pivot","tracks"):
                clean = reader.detect(text)
                read_ms = (time.process_time()-start)*1000
                t = time.process_time()
                c = reader.certify(text)
                check_ms = (time.process_time()-t)*1000
                scores = {k:reader.detect(v) for k,v in edits.items()}
                assert scores["clean"]==scores["retype"]==clean==c.clean
                for a,b in (("replace","substitution"),("insert","insertion"),("delete","deletion")):
                    assert scores[a]<=getattr(c,b)<=c.worst
                scores.update(worst=c.worst)
                entry = dict(values=scores,read_ms=read_ms,check_ms=check_ms,certificate=asdict(c))
                if arm=="pivot":
                    entry["calibrated"] = {k:float(calibrated(v,refs[key])) for k,v in scores.items()}
            else:
                def measure(t):
                    result = reader.detect(native.encode(t,add_special_tokens=False).ids)
                    return result["pairs" if arm=="kgw" else "direction"]
                clean = measure(text)
                read_ms = (time.process_time()-start)*1000
                scores = {k:measure(v) for k,v in edits.items()}
                assert clean==scores["clean"]
                entry = dict(values=scores,normalized={k:measure(lexical_text(v)) for k,v in edits.items()},
                             read_ms=read_ms)
            measures[arm]=entry
        prof[tag]=dict(nwords=len(words(text)), measures=measures)
    return prof


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("model",choices=("fast","ar4"))
    cli.add_argument("stage",choices=STAGES)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--join",action="store_true")
    cli.add_argument("--models",type=Path)
    cli.add_argument("--tokenizer",type=Path)
    a=cli.parse_args()
    rows=list(packet(a.root,a.model,a.stage))
    profile=a.model+"_"+a.stage
    if a.out:
        review(rows,a.out,profile,join=a.join)
    if a.models:
        if not a.tokenizer:
            cli.error("Pass --tokenizer for canonical Qwen3 0.6B")
        save(HERE/("scores_"+profile+".json"), score(rows,a.models,a.tokenizer))
        print("verified",profile,len(rows))
