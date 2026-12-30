from itertools import product
import pytest

from research.meaning_multiview.protected import View,pack
from wassermark.meaning_text import _pieces, _Profile, SEED


@pytest.mark.parametrize('protect',[True,False])
def test_local_deltas_agree_with_full_reader(protect):
    src=['Introduction','A. Blake wrote three lines.', 'A new title',
         'Then another section', 'One part! Two parts.', 'An end.']
    dst=['Summary','T. Adams wrote a few words.', 'The earlier theme',
         'This time multiple places', 'No news! Good news.', 'The ending!']
    view=View(src,lambda s:s,protect)
    deltas=[view.delta(i,s) for i,s in enumerate(dst)]
    total=0
    for included in product([True,False],repeat=len(src)):
        x=view.base
        high=-1
        for (a,b,delta),take in zip(deltas,included):
            if not take:continue
            if a<high:break
            x^=delta
            high=b
        else:
            actual=' '.join(t if take else s for s,t,take in zip(src,dst,included))
            assert _Profile(_pieces(actual),protect,SEED).value()==x
            total+=1
    assert total>=20


@pytest.mark.parametrize('protect',[True,False])
def test_an_incompatible_fragment_is_never_silently_truncated(protect):
    view=View(['Part one','Part two.',''],lambda s:s,protect)
    assert view.delta(0,'') is None
    assert (view.delta(0,'New title.') is None)==protect
    assert (view.delta(0,'One. More words') is None)==protect
    assert view.delta(2,'New text') is None
    assert pack([0b1111111,0b10,0b110],[2,4,3])==0b110001011
