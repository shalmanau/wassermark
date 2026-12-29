"""Verify the frozen job digest and blind pairing independently of GPU scores."""
from hashlib import sha256
import json

import pytest

from research.grammar_example import blind,score_gpu as score,workload as task


def test_jobs():
    raw=(task.HERE/"gpu_input.jsonl").read_bytes()
    assert sha256(raw).hexdigest()==blind.DIGEST
    assert [json.loads(line) for line in raw.splitlines()]==task.jobs()
    assert task.check()==0
    assert len(task.jobs())==36


def synthetic():
    answers=[]
    grades={}
    for i in range(len(task.TASKS)):
        grades[str(i)]=["1111" if a!="concepts" else "0111" for m,a in blind.permutation(i)]
        for family in task.MODELS:
            for a in task.ARMS:
                text=task.sentence(i,a)
                assert text
                answers.append(dict(source=i,model=family,arm=a,text=text,capped=False,
                                    seconds=1.,sampler=.1,tokens=50,prompt_tokens=100,forwards=20))
    return answers,grades


def test_grades_and_translations():
    answers,labels=synthetic()
    report=score.evaluate(answers,list(reversed(answers)),labels)
    for model in report["models"].values():
        assert model["comparison"]["example_only"]==12
        assert model["table"]["concepts"]["strict"]==0
        assert model["table"]["example"]["strict"]==12
        assert model["table"]["example"]["joint_mt"]==12
        assert model["table"]["example"]["prefix"]==12
    assert report["passed"]
    mt=[dict(r,capped=r["model"]=="fast") for r in answers]
    report=score.evaluate(answers,mt,labels)
    assert not report["passed"]
    assert report["models"]["ar"]["passed"]
    assert report["models"]["fast"]["table"]["example"]["joint_mt"]==0
    with pytest.raises(ValueError):
        score.evaluate(answers,mt[1:],labels)
