"""Known-answer checks independent of S20c editor outputs."""
from collections import Counter
import json
from math import sqrt
from pytest import approx
from scipy.special import ndtr

from research.bilingual_prose.editor_data import EDITS, blind_labels
from research.bilingual_prose.editor_eval import block_pvalue, evaluate_view, holm, paths
from research.bilingual_prose.editor_tasks import ARMS, HERE, KEYS, PROMPTS, TOPICS, labels
from research.bilingual_prose.prepare import sha
from research.bilingual_prose.reader import Reader, coordinates


def test_s20c_assignments():
    tasks = [json.loads(v) for v in (HERE/"gpu_input.jsonl").read_bytes().splitlines()]
    assert len(tasks) == len(labels()) == len(set(labels())) == 148
    assert sha(HERE/"gpu_input.jsonl") == json.loads((HERE/"gpu.json").read_bytes())["args"][-1]
    packet = {}
    counts = Counter()
    for i, (row, (topic, arm, seed, edit)) in enumerate(zip(tasks, labels(), strict=True)):
        k = (topic, arm, seed)
        assert row["id"] == i and set(row) == {"id", "input", "instruction", "limit"}
        assert row["input"] == packet.setdefault(k, row["input"])
        assert (row["instruction"], row["limit"]) == PROMPTS[topic][edit]
        counts[topic, arm, edit] += 1
    assert len(packet) == 74
    for topic in TOPICS:
        assert set(blind_labels(topic)) == {(topic, arm, seed) for arm in ARMS[:-1] for seed in KEYS[:2]}
        for arm in ARMS:
            for edit in EDITS:
                assert counts[topic, arm, edit] == (1 if arm=="plain" else 12)


def test_one_gap_scores_match_brute_force():
    raw = Reader(None, "word")
    for seed in (2, 22):
        for n in range(1, 10):
            rows = [raw.vector("word " + chr(97+j)) for j in range(n)]
            def score(phrases, slots):
                return sum(w * coordinates(j, t, [seed])[0] for i,j in zip(phrases,slots,strict=True)
                           for t,w in rows[i].items()) / sqrt(len(phrases))
            keep = list(range(n))
            expected = {"strict":score(keep,keep)}
            if n>1:
                for i in keep:
                    expected[f"drop-{i}"] = score(keep[:i]+keep[i+1:], keep[:-1])
            for i in range(n+1):
                expected[f"skip-{i}"] = score(keep, [k for k in range(n+1) if k != i])
            got = dict(paths(rows,seed))
            assert got == approx(expected)
            text = ". ".join("word " + chr(97+j) for j in range(n))
            report, _ = evaluate_view(raw, text, seed, text)
            assert report["strict"] == approx(ndtr(-expected["strict"]))
            assert report["diagnostic"] == approx(min(1.,len(expected) * ndtr(-max(expected.values()))))
    report, _ = evaluate_view(raw,"",8,"x")
    assert report["strict"] == report["diagnostic"] == 1.


def test_shared_key_block_signs():
    assert block_pvalue([0]*12) == 1.
    assert block_pvalue([1,1,1] + [0]*9) == 1/8
    assert block_pvalue([2,-1]) == .5
    assert block_pvalue([-2,1]) == .75
    p = holm({"a":.01,"b":.11,"c":.009,"d":.73})
    assert p == approx({"a":.036,"b":.22,"c":.036,"d":.73})


def test_s20c_export_and_conditional_agreement():
    from research.bilingual_prose.editor_data import read_run
    from research.bilingual_prose.editor_eval import counts,paired
    run,data = read_run(HERE / "editor")
    prior = json.loads((HERE / "editor_results.json").read_bytes())
    posterior = json.loads((HERE / "conditional_editor.json").read_bytes())
    assert len(data) == 74 and run == prior["run"]
    assert sha(HERE / "editor/outputs.jsonl") == prior["outputs_sha256"] == posterior["outputs_sha256"]
    assert paired(prior["rows"]) == (prior["paired"],prior["gate"])
    assert json.loads(json.dumps(counts(prior["rows"]))) == prior["counts"]
    assert posterior["projection"]["index_mismatches"] == 0
    assert posterior["views"] == ["original","marian","translate","paraphrase"]
    checks = {(r["topic"],r["seed"],r["arm"]): r for r in prior["rows"]}
    assert len(checks) == len(posterior["rows"]) == 96
    for row in posterior["rows"]:
        key = row["topic"],row["seed"],row["arm"]
        for level,scores in row["values"].items():
            for j in (0,2,3):
                view = posterior["views"][j]
                assert scores["raw"][j] == (checks[key][view]["strict"] <= float(level))
                assert 0. <= scores["joint"][j] <= min(scores["single"][0],scores["single"][j])+1.e-10


def test_s20d_editor_pairs_match_independent_quadrature():
    from math import exp, pi, sqrt
    from scipy.integrate import quad
    from scipy.special import ndtri
    posterior = json.loads((HERE / "conditional_editor.json").read_bytes())
    for row in posterior["rows"]:
        for level,stats in row["values"].items():
            z = -ndtri(float(level))
            a = sqrt(1-row["leverage"][0])
            x = (z-row["mean"][0])/a
            for j in (2,3):
                b = sqrt(1-row["leverage"][j])
                y = (z-row["mean"][j])/b
                rho = row["cov_to_A"][j]/(a*b)
                def integrand(u):
                    return exp(-u*u/2)*ndtr((rho*u-y)/sqrt(1-rho*rho))/sqrt(2*pi)
                expected = quad(integrand,max(x,-13.),max(13.,x),epsabs=1e-13,epsrel=1e-13)[0]
                assert stats["joint"][j] == approx(expected,abs=1e-11)
