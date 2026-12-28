"""S12r byte-length rates and alphabet coverage on fixed and fresh keys."""
from collections import Counter
import gc
from statistics import mean

import numpy as np

from wassermark.sentence_rate import COUNTS, RateSentenceBytes
from .common import FOLDER, NAMES, SEEDS, dump, key, reader, source


def system(profile,k):
    if profile in ("A","B"):
        return reader(profile,k)
    if profile in ("Ar","Br"):
        return RateSentenceBytes(k,sync=profile=="Br")
    raise ValueError("unknown system")


def observe(p,tag):
    r = p.reader
    rate = isinstance(r,RateSentenceBytes)
    family = tag if rate else (0,0,1,2,2,3,3,3,3)[tag]
    rank = p.family_rank(tag) if rate else p.rank(tag*8)
    width = r.widths[family]
    available = p.available_family(tag) if rate else p.available(tag)
    allowed = r.rank_limit(p.n) >= width
    total = COUNTS[tag]
    assert 0 <= available <= total and (rank < width or available == total)
    return dict(width=width,rank=rank,total=total,available=available,
                fraction=available/total,shift_mean=2.**(rank-width) if allowed else 0.)


def summarize(xs):
    return dict(n=len(xs),width=xs[0]["width"],total=xs[0]["total"],
                rank_histogram=dict(sorted(Counter(x["rank"] for x in xs).items())),
                full=sum(x["available"]==x["total"] for x in xs),
                zero=sum(x["available"]==0 for x in xs),
                mean_fraction=mean(x["fraction"] for x in xs),
                shift_mean=mean(x["shift_mean"] for x in xs))


def main():
    rows = {name:source(name)[0] for name in NAMES}
    rng = np.random.default_rng(85428)
    fresh = [rng.bytes(44) for _ in range(256)]
    fixed,summary,targets = {},{},{}
    for profile in ("A","Ar","Br"):
        tags = tuple(range(9 if profile=="A" else 11))
        raw = {name:{tag:[] for tag in tags} for name in NAMES}
        fixed[profile] = {}
        for seed in SEEDS:
            r = system(profile,key(seed))
            block = fixed[profile][seed] = {}
            for name,src in rows.items():
                p = r.prepare(src)
                block[name] = {tag:observe(p,tag) for tag in tags}
        for j,k in enumerate(fresh):
            r = system(profile,k)
            for name,src in rows.items():
                p = r.prepare(src)
                for tag in tags:
                    raw[name][tag].append(observe(p,tag))
            if (j+1) % 32 == 0:
                gc.collect()
        s = summary[profile] = {}
        for name,group in raw.items():
            s[name] = {tag:summarize(xs) for tag,xs in group.items()}
            print(profile,name," ".join(
                f"{tag}:{x['full']}={x['mean_fraction']:.8f}" for tag,x in s[name].items() if tag>=4),
                flush=True)
        targets[profile] = [mean(raw[name][tag][j]["fraction"] for name in NAMES for tag in (5,6,7))
                            for j in range(len(fresh))]
    gain = np.subtract(targets["Ar"],targets["A"])
    result = dict(mean=float(gain.mean()),n=len(gain),negative=int((gain<0).sum()),
                  median=float(np.median(gain)),positive=int((gain>0).sum()),
                  fractions={p:mean(v) for p,v in targets.items()})
    print(result,flush=True)
    dump(FOLDER/"rate_capacity.json",dict(seed=85428,fixed=fixed,summary=summary,
                                           gain=result,paired_means=targets))


if __name__ == "__main__":
    main()
