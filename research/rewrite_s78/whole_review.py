"""Blind S78-B reading. Review only pairs that were never presented in A or A2."""
from __future__ import annotations

import argparse
from pathlib import Path
from random import Random

from .audit import PEOPLE, prepare, reviews, sample
from .source import HERE, read, save, checksum
from .whole import choose, sites, path_score


def load_data(base):
    src=read(base/"pairs.json")
    origin=read(base/"pool.json")
    old={int(k):v for k,v in (origin["early"]|origin["supplement"]).items()}
    assert len(old)==99
    seen={(src[i]["doc"],src[i]["sentence"],src[i]["alt"]):i for i in old}
    if len(seen)!=99:
        raise ValueError("Duplicate prior evaluations")
    rows=[]
    previous={}
    refs=[]
    directory=base/"whole"
    meta=read(directory/"run.json")
    if meta["source"]!=checksum(base/"pairs.json"):
        raise ValueError("Wrong pilot inputs")
    baseline=sample(src,read(base/"docs.json"),[True]*len(src))
    for j,(site,ref) in enumerate(zip(sites(base),baseline,strict=True)):
        row=read(directory/f"{j:02d}.json")
        if (row["site"]!=vars(site) or row["implementation"]!=meta["implementation"]
                or row["source"]!=meta["source"]):
            raise ValueError("Changed inputs or code")
        if row["choice"]!=choose(row["variants"]):
            raise ValueError("Overridden rank")
        for r in row["variants"]:
            if (r["J"]!=path_score(r["xx"],r["xy"],r["yx"],r["yy"])
                    or r["F"]!=r["xy"] or r["bpe"]>6):
                raise ValueError("Wrong crossed scores")
        matched={}
        new={}
        for arm,k in row["choice"].items():
            if k is None:
                matched[arm]=None
                continue
            t=row["variants"][k]
            alt=site.render(t["word"])
            a=seen.get((site.doc,site.sentence,alt))
            if a is not None:
                matched[arm]=f"a{a}"
                previous[f"a{a}"]=old[a]
            else:
                if alt not in new:
                    new[alt]=len(rows)
                    rows.append(dict(src=site.src,alt=alt))
                matched[arm]=new[alt]
        for arm in ("P","G"):
            idx=ref["pair_ids"][arm]
            matched[arm]=f"a{idx}"
            previous[f"a{idx}"]=old[idx]
        refs.append(dict(doc=site.doc,pair=matched,status=row["status"],seconds=row["seconds"],
                         num=len(row["variants"]),bpe=[v["bpe"] for v in row["variants"]]))
    if len(refs)!=32:
        raise ValueError("Incomplete run")
    return rows,refs,previous,meta


def packets(rows):
    ids=list(range(len(rows)))
    Random(78006).shuffle(ids)
    return {p:{i:dict(id=j,**rows[i]) for j,i in enumerate(ids[k::len(PEOPLE)],1)}
            for k,p in enumerate(PEOPLE)}


def summarize(refs, grades):
    out={}
    for arm in ("P","G","L","F","J","JT"):
        tags=[x["pair"][arm] for x in refs]
        codes=[grades[tag]["grade"] if tag is not None else "---" for tag in tags]
        ok=[x=="111" for x in codes]
        public=[x for x,t in zip(codes,refs,strict=True)
                if t["doc"].startswith(("gazeta","sberquad"))]
        out[arm]=dict(n=len(refs),delivered=sum(t is not None for t in tags),good=sum(ok),
                    criteria=[sum(c[i]=="1" for c in codes) for i in range(3)],
                    public_good=public.count("111"),public_meaning=sum(c[0]=="1" for c in public),
                    public_wrong=sum(c[0]=="0" for c in public),codes=codes)
    decision=bool(out["J"]["good"]>=26 and out["J"]["good"]>max(out["L"]["good"],out["F"]["good"])
                       and out["J"]["public_wrong"]==0)
    pairs={}
    for a,b in (("L","F"),("L","J"),("F","J"),("P","J"),("G","J")):
        pairs[a+b]=dict(shared=sum(t["pair"][a] is not None and t["pair"][a]==t["pair"][b] for t in refs),
                        only_left=sum(x=="111" and y!="111" for x,y in zip(out[a]["codes"],out[b]["codes"])),
                        only_right=sum(y=="111" and x!="111" for x,y in zip(out[a]["codes"],out[b]["codes"])))
    return dict(quality=out,passed=decision,overlap=pairs)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("mode",choices=("blind","finish"))
    args=p.parse_args()
    base=args.folder
    if base.resolve().is_relative_to(HERE.parents[1]):
        raise ValueError("Keep texts local outside the repository")
    rows,refs,previous,meta=load_data(base)
    pack=packets(rows)
    if args.mode=="blind":
        prepare(base/"whole",pack)
    else:
        new=reviews(base/"whole",pack)
        final=summarize(refs,previous|new)
        save(base/"whole"/"summary.json",dict(**final,meta=meta,positions=refs,new=new,previous=previous))
        print("decision",final["passed"],"new",len(new))
        for mode,quality in final["quality"].items():
            print(mode,quality["delivered"],quality["good"],quality["criteria"],quality["public_wrong"])
