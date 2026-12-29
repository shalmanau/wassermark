from random import Random
import numpy as np

from .complete import expected_tests, union_pair, sort_circle, observed
from .engine import R, M, mass, shift
from .patches import manual, sentences
from .transfer import filtered, train, transfer
from research.prose_model.priced import wide_decode


def test_two_widths_and_early_stop():
    rng = Random(621556)
    for r in range(2,57):
        for _ in range(12):
            h = [rng.randrange(r) for _ in range(rng.randint(1,r))]
            spans = sorted([sorted(rng.sample(range(r+1),2)) for _ in range(2)],
                           key=lambda p:p[1]-p[0])
            assert union_pair(*sort_circle(h,r),*spans,r)==mass(h,spans,r)
            width = spans[0][1]-spans[0][0]
            direct = [next((n for n,a in enumerate(h,start=1) if (a+z)%r<width),None)
                      for z in range(r)]
            count = expected_tests(h,width,r)
            assert count["trials_sum"] == sum(n or len(h) for n in direct)
            assert count["success_trials_sum"] == sum(n or 0 for n in direct)


def test_wide_classes():
    z = shift(9)
    h = np.array([0,256,257*8,654*8,527360,527360+675*1024,R-1])
    v = (h-z)%R
    answer = observed(v,9)
    raw = {val[1] for x in h if (val:=wide_decode(x)) and val[0]==16}
    letters = {i for i in raw if 97<=i%256<=122 and 97<=i//256<=122}
    assert answer["wide_regular"] == len(raw-letters)
    assert answer["wide_letters"] == len(letters)


def test_guard():
    s = ["Вечером я спешил в небольшой дом.", "Я зашёл за хлебом и застал там друзей."]
    spec = [[["небольшой","маленький"]],[["зашёл за хлебом","зашёл, чтобы купить хлеб"]]]
    options,loss = filtered(s,[manual(x,y) for x,y in zip(s,spec)])
    assert [len(row) for row in options] == [1,1]
    assert loss == {"scope":1,"clause":1}


def test_literal():
    rules = train([("после встреч","по окончании встреч")])
    found = transfer("По привычке я пел после встреч с друзьями.",rules)
    assert any("по окончании встреч" in p.forms for p in found)
