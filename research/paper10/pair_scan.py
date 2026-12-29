"""A single, cached, whole-page scan per predeclared trial. No decoder calls."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import json
from time import perf_counter
import subprocess

import numpy as np

from . import audit,sheet
from wassermark import event_extra as lex

CASES={"positive":(1,2),"partial":(2,),"conflict":(2,),
       "negative":(1,2),"negative_partial":(2,)}
WORDS=("небо","вода","окно","стол","кофе","рука","calendar","sandwich",
       "language","festival","mountain","football")


@dataclass(frozen=True)
class Sample:
    i:int
    case:str

    def __post_init__(self):
        if self.i not in range(12) or self.case not in CASES:
            raise ValueError("Not a scheduled example")

    @property
    def lesson(self):
        value=int(np.random.default_rng([975107,self.i]).integers(65536))
        return sheet.Lesson(975101+self.i,value,WORDS[self.i])

    @property
    def negative(self):
        return self.case.startswith("negative")

    def passages(self):
        if self.negative:
            g=np.random.default_rng([975117,self.i])
            options=tuple(zip(*(g.permutation(q)[:3].tolist()
                                for q in sheet.gv.CAPACITY),strict=True))
            chosen=sheet.st.best(options)
            body={(1,lang):sheet.st.render(chosen,lang,0) if chosen else None
                  for lang in sheet.LANG}
            r=np.random.default_rng([975119,self.i])
            events=tuple(zip(*(r.permutation(lex.Q)[:8].tolist() for _ in range(3)),
                             strict=True))
        else:
            body=self.lesson.passages()
            reader=sheet.CompleteExerciseReader(None,sheet.ExerciseKey.demo(self.lesson.seed))
            events=reader.events.encode(self.lesson.expected(2))
        j=self.i%8
        for lang in sheet.LANG:
            rows=[list(r) for r in events]
            if self.case.endswith("partial"):
                if lang=="ru":
                    rows[j][1]=None
                else:
                    rows[(j+1)%8][2]=None
            if self.case=="conflict" and lang=="en":
                used={row[2] for row in rows}
                rows[j][2]=next(k for k in range(lex.Q) if k not in used)
            body[2,lang]=lex.render(tuple(map(tuple,rows)),lang)
        return body


def trial(pdf,body,visible,page,dpi,models,path,times):
    tag=dict(pdf=audit.digest(pdf),page=page,dpi=dpi,models=audit.OCR_HASH)
    if path.exists():
        record=json.loads(path.read_bytes())
        if not all(record[k]==v for k,v in tag.items()):
            raise ValueError("Existing cache differs from frozen input")
        return record
    if any(not body[page,lang] for lang in sheet.LANG):
        tag["skip"]="no_passage"
    else:
        img=audit.raster(pdf,page,dpi)
        tag.update(shape=list(img.shape),pixels=audit.digest(img.tobytes()),source=visible[page])
        start=perf_counter()
        try:
            tag["ocr"]=audit.recognize(img,dpi,"rus+eng",models)
        except (subprocess.CalledProcessError,UnicodeDecodeError) as err:
            tag["skip"]=type(err).__name__
        times[dpi].append(perf_counter()-start)
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(tag,ensure_ascii=False),encoding="utf-8")
    temp.replace(path)
    return tag


def run(models,cache,out):
    audit.check_models(models)
    cache.mkdir(parents=True,exist_ok=True)
    records=[]
    times={dpi:[] for dpi in audit.DPI}
    for i in range(len(WORDS)):
        for name,pages in CASES.items():
            task=Sample(i,name)
            if len(task.lesson.expected(2))!=8:
                raise ValueError("Scheduled message must contain eight bytes")
            pdf,body,visible=sheet.document(task,allow_empty=True)
            print(f"Scanning {i:02d} {name}",flush=True)
            for page in pages:
                for dpi in audit.DPI:
                    dest=cache/f"{i:02d}-{name}-{page}-{dpi}.json"
                    rec=trial(pdf,body,visible,page,dpi,models,dest,times)
                    records.append(dict(i=i,case=name,**rec))
    if len(records)!=168:
        raise ValueError("Missing or repeated trials")
    audit.write(out,records)
    for dpi,series in times.items():
        if series:
            print(dpi,"n",len(series),"median(s)",np.median(series))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models",type=Path,required=True)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.models,args.cache,args.out)
