"""S44, frozen isolated word replacements and left-to-right accumulation."""
import json
import statistics
import sys

from research.word_boundary.score import Readers, LEVELS
from research.word_boundary.workload import KEYS
from wassermark.prose_generate import vocabulary
from .extract import HERE, checked, index, manifest, overwrite, sources


RULES = {"kgw": "kgw", "clockmark": "clockmark", "tracks": "rim1"}
ARCHIVE = "d6867a4b815f1f497955373f2541601f71b389fae8a957e9e3b4a6275949e4c0"
LOCK = "bd3571ea20013c3760c90153432a519cf34b100a442ebfc83a9be66f73686d09"


def replay(tokenizer):
    tok = vocabulary(tokenizer)
    readers = {k: Readers(tok,k) for k in KEYS}
    src = sources()
    current = checked(HERE/"edits.json",LOCK)
    assert current == manifest()
    previous = index(checked(HERE.parent/"word_boundary/results.json",ARCHIVE)["records"])
    earlier = index(json.loads((HERE.parent/"proofreading/results.json").read_bytes())["records"])
    output = []
    for row in current:
        item = row["source"],row["arm"]
        raw,revision = src[item]
        ref = previous[item]
        r = readers[ref["key"]]
        for rule in (RULES.values() if row["arm"] == "plain" else (RULES[row["arm"]],)):
            def detect(t):
                if rule == "kgw":
                    return float(r.kgw.detect(r.ids(t))["pairs"])
                if rule == "clockmark":
                    return float(r.clock.detect(r.ids(t))["direction"])
                return float(r.tracks["rim1"].detect(t))

            p = detect(raw)
            assert p == ref["scores"][rule]["clean"] == earlier[item]["scores"][rule]["before"]
            complete = detect(revision)
            assert complete == earlier[item]["scores"][rule]["after"]
            edits = row["edits"]
            single = [detect(overwrite(raw,[z])) for z in edits]
            result = dict(source=item[0],arm=item[1],key=ref["key"],rule=rule,
                          clean=p,complete=complete,single=single,edits=edits)
            if rule == "rim1":
                cert = r.tracks["rim1"].certify(raw)
                assert cert.clean == p
                assert all(q <= cert.substitution <= cert.worst for q in single)
                result.update(substitution=cert.substitution,worst=cert.worst)
            for label,seq in (("primary",edits),("strict",[z for z in edits if z["context2"]])):
                result[label] = [p]+[detect(overwrite(raw,seq[:j])) for j in range(1,len(seq)+1)]
            output.append(result)
    assert len(output) == 72
    return output


def save(name,data):
    (HERE/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


# Summaries keep the original text as the experimental unit.
def summarize(rows,level,limits,subset):
    assert len(rows) == 12
    active,eligible,lost,witnesses,certified = [],[],[],[],[]
    cumulative,full_retained = {},[]
    ratios = []
    failed = total = new_fp = negative = 0
    for row in rows:
        def passes(p):
            return p <= level and (limits is None or p < limits[row["key"],row["rule"],level])

        idx = row["source"]
        pairs = [(e,p) for e,p in zip(row["edits"],row["single"],strict=True)
                 if subset == "primary" or e["context2"]]
        seq = row[subset]
        assert len(seq) == len(pairs)+1 and row["clean"] == seq[0]
        if pairs:
            assert pairs[0][1] == seq[1]
        if not passes(row["clean"]):
            if pairs:
                negative += 1
                new_fp += int(any(passes(p) for _,p in pairs))
            continue
        active.append(idx)
        if not pairs:
            continue
        eligible.append(idx)
        if passes(row["complete"]):
            full_retained.append(idx)
        cumulative[idx] = [passes(p) for p in seq]
        bad = [(e,p) for e,p in pairs if not passes(p)]
        if "worst" in row and passes(row["worst"]):
            assert not bad
            certified.append(idx)
        if bad:
            lost.append(idx)
            first,p = bad[0]
            witnesses.append(dict(source=idx,clean=row["clean"],after=p,**first))
        ratios.append(len(bad)/len(pairs))
        failed += len(bad)
        total += len(pairs)
    curves = {}
    for cap in (2,4,8):
        group = [k for k,d in cumulative.items() if len(d)>cap]
        steps = (j for j in (0,1,2,4,8) if j<=cap)
        curves[str(cap)] = dict(sources=group,
            retained={str(j):sum(cumulative[k][j] for k in group) for j in steps} if group else None)
    no_edits = sum(len(r[subset])==1 for r in rows)
    return dict(n=len(rows),without_edits=no_edits,positive=active,eligible=eligible,
                certified=certified if "worst" in rows[0] else None,lost=lost,
                first_losses=witnesses,total_positions=total,failed_positions=failed,
                mean_loss=statistics.mean(ratios) if ratios else None,
                negative_eligible=negative,gained_any=new_fp,curves=curves,
                full_retained=full_retained,adequate_coverage=len(eligible)>=6,
                gate="fail" if lost else ("insufficient" if len(eligible)<6 else "pass"))


def summary(data):
    tab = json.loads((HERE.parent/"word_controls/results.json").read_bytes())["records"]
    limits = {(r["key"],r["method"],r["level"]):r["cutoff"] for r in tab if r["lang"]=="ru"}
    assert len(limits) == len(RULES)*len(KEYS)*len(LEVELS)
    assert all(r["cutoff"] == limits[r["key"],r["method"],r["level"]]
               for r in tab if r["lang"]=="ru")
    result = []
    for subset in ("primary","strict"):
        for name,table in (("nominal",None),("calibrated",limits)):
            for level in LEVELS:
                marked = {}
                plain = {}
                for arm,rule in RULES.items():
                    matched = [r for r in data if r["rule"]==rule]
                    marked[arm] = summarize([r for r in matched if r["arm"]==arm],level,table,subset)
                    plain[arm] = summarize([r for r in matched if r["arm"]=="plain"],level,table,subset)
                common = set.intersection(*(set(g["eligible"]) for g in marked.values()))
                joint = {a:sorted(common.intersection(g["lost"])) for a,g in marked.items()}
                result.append(dict(subset=subset,cutoff=name,level=level,marked=marked,
                                   plain=plain,common_sources=sorted(common),common_lost=joint))
    return result


if __name__ == "__main__":
    data = replay(sys.argv[1])
    save("scores.json",data)
    save("results.json",summary(data))
