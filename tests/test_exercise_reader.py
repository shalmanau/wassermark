import numpy as np
import pytest
from wassermark import grammar_verb as gv, grammar_structure as gs
from wassermark.exercise_reader import (CompleteExerciseReader, ExerciseKey,LocalExerciseReader,
                                       close_roles,complete_request,NestedScores)


def test_archive_compatibility_and_key_bytes():
    key=ExerciseKey.fresh()
    raw=key.to_bytes()
    assert ExerciseKey.from_bytes(raw)==key
    for bad in (b"",raw[:-1],raw+b"x",raw[6:],raw[:6]+bytes(415)+raw[421:]):
        with pytest.raises(ValueError):
            ExerciseKey.from_bytes(bad)
    with pytest.raises(ValueError):
        ExerciseKey.demo(2).to_bytes()


def test_nested_level_and_cleaned_two_losses():
    r=CompleteExerciseReader(None,ExerciseKey.demo(2039))
    text="После бури рассеянный фермер нёс лёгкую коробку мимо площадки."
    check="После бури фермер нёс коробку мимо площадки."
    altered=check.replace("нёс","держал")
    for t in (text,check,altered,text.upper(),text.replace("бури","шторма")):
        scores=r.evaluate(t)
        assert isinstance(scores,NestedScores)
        for level in (.001,.01):
            h=scores.decide(level)
            old=r.grammar.detect(t,alpha=level)
            assert (h.detected,h.bits,h.value)==(old.detected,old.bits,old.value)
    assert r.detect(text).value==r.detect(check).value==2026
    assert r.detect(check).p<.001 and not r.detect(altered).detected
    assert r.detect(altered,alpha=.01).value==2026


def test_receivers_work_without_any_weights_on_all_three_profiles():
    r=CompleteExerciseReader(None,ExerciseKey.demo(2039))
    for t,address,b,v in ((r.cities.write(16,2026),"daylight",16,2026),
                          (r.events.write(b"abcdefgh"),"events",64,int.from_bytes(b"abcdefgh","big")),
                          (r.grammar.write(lang="en",rng=np.random.default_rng(413)),"grammar",0,None)):
        h=r.detect(t)
        assert h.detected and h.channels==(address,) and (h.bits,h.value)==(b,v)
    with pytest.raises(ValueError):
        r.detect("This unrelated text requires a tokenizer.")


def test_window_has_the_right_endpoints_and_does_not_repeat_the_keyed_test():
    r=CompleteExerciseReader(None,ExerciseKey.demo(2039))
    terms="бури рассеянный фермер нес легкую коробку".split()
    assert close_roles(" ".join(terms[:1]+["так"]*11+terms[1:]))
    assert not close_roles(" ".join(terms[:1]+["так"]*12+terms[1:]))
    dispersed=(" "+" ".join(["так"]*18)+" ").join(terms+["площадки"])
    assert not close_roles(dispersed)
    assert LocalExerciseReader.select_grammar(dispersed) is None
    assert r.detect(dispersed).value==2026
    assert complete_request(dispersed+" потерял") is None
    assert not gs.support("Вопрос без упражнения")
