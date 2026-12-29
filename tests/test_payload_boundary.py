"""The S38 tests do not need a tokenizer download."""
from types import SimpleNamespace
import numpy as np
import pytest

from research.payload_boundary.boundary import BoundaryPayload
from research.payload_boundary.reader import Double, known, layout, read, secret, vectors
from wassermark.prose_payload import ProsePayload
from wassermark.walsh_clock import WEIGHTS, scores
from wassermark.walsh_local import cell


class ByteToy:
    def encode(self, text, *, add_special_tokens=False):
        tokens = [("Ġ" if i else "")+c if j==0 else c
                  for i, t in enumerate(text.split()) for j, c in enumerate(t)]
        ids = [ord(t[-1])+int(len(t)>1)*5000 for t in tokens]
        return SimpleNamespace(ids=ids, tokens=tokens)


def test_weighted_exact_small_and_larger():
    d = Double()
    for h, r in [(0,0), (0,3), (2,1), (6,4), (9,0), (11,4), (82,127)]:
        pmf = np.array([1.])
        for weight in [2]*h+[1]*r:
            pmf = np.convolve(pmf, np.bincount(weight*WEIGHTS)/32.)
        tail = pmf[::-1].cumsum()[::-1]
        for s in np.linspace(0,len(pmf)-1,51,dtype=int):
            v = d.sf(h,r,int(s))
            if h+r <= 10:
                assert v == tail[s]
            else:
                assert v+1e-28 >= tail[s]*(1.-1e-13)
                assert v <= tail[s]*(1.+2e-8)+1e-24
    with pytest.raises(ValueError):
        d.sf(-1,4,0)


@pytest.mark.parametrize("text",["", "куст ёж", "Ток ток Ток-ТОК, ток ток ток ток ёж? x",
                                 "a a foobar a ac bd c df ghi j k"])
def test_layout_preserves_counts_and_original_reader(text):
    tok = ByteToy()
    profile = ProsePayload(tok, secret(3643))
    x = layout(tok,text)
    assert sum(x.head) == max(x.wc-1,0)
    out, _ = read(profile, x, Double())
    assert out["A"] == profile.candidates(text)
    assert out["H"] == BoundaryPayload(tok, secret(3643)).candidates(text)
    if x.wc < 8:
        assert all(known(s)==1. for choices in out.values() for s in choices.values())
        return
    for b in (8,16):
        v = vectors(profile,x,b)
        assert np.array_equal(v["D"],v["A"]+v["H"])
        direct = {cell(a, i):1 for flag,(a,i) in zip(x.head,x.events,strict=True) if flag}
        z = profile.encoders[b].tables(direct)
        assert np.array_equal(v["H"],scores(*z,b))
        if b==8:
            slow = [0]*256
            for (a,i),flag in zip(x.events,x.head,strict=True):
                symbols, rows = profile.encoders[b].tables({cell(a,i):1})
                for m in range(256):
                    shift = sum(((int(r)&m).bit_count()%2)<<j for j,r in enumerate(rows[0]))
                    slow[m] += int(WEIGHTS[int(symbols[0])^shift])*(1+int(flag))
            assert np.array_equal(slow,v["D"])


def test_rank_guard_strict_at_equal_cut():
    from research.payload_boundary.negative import calibrated
    arrays = [np.arange(100)/10000]*2+[np.arange(100)/5000]
    p = np.array([-.0, .0001, .0039, .004])
    got = calibrated(p,arrays)
    # First two arrays include 1, 2, 40 and 41 values no larger than p.
    assert np.allclose(got,[2/101,3/101,41/101,42/101])
    for alpha in (.1,.5):
        cut = min(a[int(alpha*101)-1] for a in arrays)
        assert calibrated(cut, arrays)>alpha
        assert calibrated(np.nextafter(cut,-np.inf), arrays)<=alpha


def test_rejection_and_wrong_width_are_distinct():
    from research.payload_boundary.evaluate import counts
    def trial(p):
        marker = [0,p,1,100]
        r = [[17,.0005,1,100],[31,.9,1,100]]
        return [marker]+[r]*3
    r = dict(info=dict(arm="8",truth=17,strict=True),obs=dict(
        clean=trial(1.),natural=trial(.0003)))
    clean = counts([r],"A",.01,"clean")
    edited = counts([r],"A",.01,"natural")
    assert clean["right"]==clean["raw_right"]==clean["strict_right"]==1
    assert edited["wrong_width"]==edited["known_right"]==edited["known_lost"]==1
    assert edited["preserved"]==edited["abstain"]==0 and edited["already"]==1


def test_paired_block_test_requires_both_replies_and_tracks_new_errors():
    from research.payload_boundary.pilot import pair_test
    def trial(marked):
        marker = [0,1.,1,150]
        win, reject = [5,.0001,1,100],[7,1.,1,100]
        h = [win,reject] if marked=="8" else [reject,win]
        return [marker,[reject,reject],h,h]
    rows = [dict(info=dict(question=i,arm=b,truth=5),
                 obs=dict(clean=trial(b),natural=trial(b)))
            for i in range(12) for b in ("8","16")]
    strong = pair_test(rows,"H",.01)
    assert strong["passed"] and strong["gains"]==24 and strong["p"]==1/4096
    rows[0]["obs"]["natural"] = trial("16")
    bad = pair_test(rows,"H",.01)
    assert bad["gains"]==23 and not bad["passed"] and bad["new_wrong"]==1
    del rows[0]["obs"]["natural"]
    missing = pair_test(rows,"H",.01)
    assert missing["gains"]==23 and missing["new_wrong"]==0


def test_paired_negative_key_schedule():
    from research.payload_boundary.joint import schedule
    a = schedule("human")
    assert np.array_equal(a,schedule("chat"))
    assert not np.array_equal(a,schedule("wiki"))
    assert len(a)==5956 and set(np.bincount(a))=={496,497}


def test_gpu_aggregation_and_report_from_synthetic_grades():
    from research.payload_boundary.pilot import MODE, analyze
    from research.payload_boundary.pilot_report import render
    from research.payload_boundary.reader import MODES,ALPHAS
    examples, records = [], []
    for i in range(12):
        for arm,b in MODE.items():
            n = 0 if b in ("presence","plain") else int(b)
            examples.append(dict(arm=arm,seconds=1.,tokens=12,decisions=13,raced=8,aligned=7,
                                 text="тест "*11,grade="1111",natural="x",capped=False,
                                 entropy=.5,sampler=.02))
            r = dict(group="S38-G",ru=True,question=i,arm=b,seed=380501+i,
                     truth=5 if n else None,strict=True,wc=11,n=17,
                     signal=dict(heads=10,total=17,sum_head=200,sum_all=310) if n else None)
            v = [[0,.5 if b!="presence" else .0001,1,17]]
            for m in MODES:
                v.append([[5,.0001 if m=="H" and n==j else .5,1,10] for j in (8,16)])
            known = [z[0] for z in v[1:]]
            edits = ("clean","natural","forced_10","forced_30","forced_50","forced_70","forced_90")
            records.append(dict(info=r,obs={kind:v for kind in edits},
                                known160=dict(clean=known,natural=known)))
    neg = dict(observations=[
        dict(alpha=alpha,key=380501+i,method=m,strict_cut=.0009,p216=1.,
             rule=rule,n=5956,count=0)
        for i in range(12) for m in MODES for alpha in ALPHAS
        for rule in ("guard","raw") for _ in range(3)])
    z = analyze(dict(answers=examples),records,neg)
    assert z["primary"]["passed"] and all(z["criteria"].values())
    meta = dict(meta=dict(device="CPU",run=1.,fetch=.2,load=2.,warm=.1,peak=7))
    report = render(z,meta,neg)
    assert "24/24" in report and "1/4096" in report
    assert "7 из 8 ранее прочитанных" not in report


def test_single_id_partition_recomputes_prefix_counts_and_discrete_bounds():
    from research.payload_boundary.single import marker
    from research.payload_boundary.certificate import fixed_bounds, materials
    from wassermark.walsh_clock import tail
    terms = "a b cv b tea bb h b b".split()
    tok = ByteToy()
    reader = BoundaryPayload(tok, secret(3643))
    observed_shift = False
    for k in (0,1,3,5,7,8):
        def changed(w):
            return " ".join(terms[:k]+[w]+terms[k+1:])
        x = layout(tok,changed("x"))
        start, = np.flatnonzero(x.head.cumsum()==k)
        suffix = {i for _,i in x.events[start+1:]}
        def retained(z):
            return [e for j,(flag,e) in enumerate(zip(z.head,z.events,strict=True))
                    if flag and j not in (start,start+1)]
        keep = retained(x)
        h = len(terms)-1
        z = fixed_bounds(reader,8,2,h,keep)
        for word in ("b","c","h","x","y"):
            body = changed(word)
            y = layout(tok,body)
            t = y.events[start][1]
            if t in suffix:
                observed_shift |= keep!=retained(y)
                continue
            assert keep==retained(y)
            panel = reader.candidates(body)
            assert panel[0].p==marker(reader,x,int(start),[t])[0]
            assert panel[16].p+1e-30>=z["competing"]
            cells = [e for flag,e in zip(y.head,y.events,strict=True) if flag]
            v = materials(reader,cells,8)
            assert min(1.,256*tail(h,int(v[2])))<=z["p"]
            assert v[2]-max(np.delete(v,2))>=z["margin"]
    assert observed_shift


def test_verify_signed_tail_zero_blocks_mixed_losses_and_weights():
    from research.payload_boundary.verify_pilot import signed_tail
    assert signed_tail([0]*12)==1
    assert signed_tail([1]*12)==1/4096
    # The observed sum 2 has one all-positive and two one-unit-loss sign patterns.
    assert signed_tail([2,1,-1,0])==3/8
    assert signed_tail([-2,-2])==1


def test_s38_lexicon_normalizes_deduplicates_and_excludes_identity():
    from research.payload_boundary.lexicon import lexicon, case_count
    rows = [SimpleNamespace(text="лес тут",natural=changed)
            for changed in ("лЁд тут","ЛЕД ТУТ","лес там","лес и")]
    vocab,picks = lexicon(ByteToy(),rows)
    assert vocab==["лед","там"]
    assert picks=={0:"лед",1:"лед",2:"там"}
    assert case_count(["лед","там","лед","лес"],vocab)==5


def test_s38_lexicon_rejects_missing_or_double_edits():
    from research.payload_boundary.lexicon import lexicon
    for new in ("лес тут","лед там"):
        with pytest.raises(ValueError):
            lexicon(ByteToy(),[SimpleNamespace(text="лес тут",natural=new)])
