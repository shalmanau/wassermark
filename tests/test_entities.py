from itertools import combinations,product
from math import comb,isqrt
import pytest
from wassermark import entities as e


def test_latin_complete_small_geometry():
    for q in range(3,9):
        known=set()
        for r in range(comb(q,2)*q*(q-2)):
            rows=e.latin_unrank(r,q)
            assert e.latin_rank(rows,q)==r
            assert e.latin_rank(rows[::-1],q)==r
            known.add(tuple(tuple(sorted(pair)) for pair in zip(*rows,strict=True)))
        assert len(known)==comb(q,2)*q*(q-2)
    assert e.N-e.P==7 and not any(e.P%i==0 for i in range(2,isqrt(e.P)+1))
    for k in (0,1,2,e.N-1,e.P-1,e.P):
        assert e.latin_rank(e.latin_unrank(k))==k
    with pytest.raises(ValueError):
        e.latin_unrank(e.N)
    with pytest.raises(ValueError):
        e.latin_rank(((0,0,0),(1,0,1)))


def test_hypergeometric_check():
    for q in range(3,6):
        alphabet=tuple(combinations(range(q),2))
        for sizes in product(range(q+1),repeat=3):
            hist=[0]*7
            for w in product(alphabet,repeat=3):
                hist[sum(v<m for pair,m in zip(w,sizes,strict=True) for v in pair)]+=1
            for t in (4,5,6):
                assert sum(hist[t:])==e.tail_count(sizes,t,q)
    assert e.C==12720
    assert e.tail_count((1,1,2),4)==25281
    assert e.tail_count((2,2,2),5)==949
    assert e.tail_count((1,2,2),5)==159
    assert .000808<e.bound((1,2,1),4)<.001


def test_lexicon_exact_and_no_typography():
    for t,rows in enumerate(e.vocabulary()):
        for i,row in enumerate(rows):
            for col in ["en","ru","form"]:
                vals=e.extract("?! "+row[col].upper()+".")
                assert vals[t]=={i} and sum(map(len,vals))==1
    assert e.extract("Zoë из Вены с Леной из Осло. Свитер и ведро.")==e.extract(
        "Zoe from Vienna and Lena from Oslo. A sweater. A bucket.")
    assert e.extract("Зои, Зои и ещё Зои")[0]=={40}
    assert e.extract("нет слов")[0]==set()


@pytest.mark.parametrize("method",e.MODES)
def test_all_widths_and_retyping(method):
    k=e.key(2039)
    reader=e.Reader(k,method=method)
    for bits,value in [(0,None),(8,0),(8,255),(16,0),(16,65535),(16,2026)]:
        events=e.select(k,bits,value,method=method)
        for lang in ("ru","en"):
            text=e.story(events,lang)
            for received in (text,"    ".join(reversed(text.upper().split()))):
                r=reader.detect(received)
                assert r.detected and (r.bits,r.value)==(bits,value) and r.matched==6
    assert not reader.detect("Just a short response.").detected
    assert not reader.from_sets([range(160)]*3).detected


def test_rs_missing_two_and_wrong_links():
    reader=e.Reader(e.key(2039))
    hit=reader.detect("Зои из Вены заказывает подарок, а покупатель из Осло выбирает ведро.")
    assert hit.detected and hit.value==2026 and hit.matched==4
    switched=reader.detect("Lena in Oslo wants a sweater. Zoe, who lives in Vienna, wants a bucket.")
    assert switched.value==hit.value and switched.matched==6
    assert not reader.detect("Zoe, Vienna, Sweden. A bucket.").detected
    assert not reader.detect("Zoe, Vienna, Oslo. A bucket.",alpha=.0005).detected
    with pytest.raises(ValueError):
        reader.from_sets(({0},{0},{-1}))


def test_key_invariants_and_lookup():
    assert e.key()!=e.key()
    assert e.key(3)==e.key(3)
    with pytest.raises(ValueError):
        e.key(True)
    with pytest.raises(ValueError):
        e.EntityKey(((0,)*160,)*3,1,0,0)
    with pytest.raises(ValueError):
        e.select(e.key(),16,2**16)
    with pytest.raises(ValueError):
        e.Reader(e.key(),method="auto")
