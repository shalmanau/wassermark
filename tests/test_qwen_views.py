import numpy as np
import pytest

from research.qwen.views import check, embed, translate


def test_reject_unaligned_questions():
    source=[dict(prompt='P'+str(i),answer='A',source=str(i)) for i in range(4)]
    generated=[dict(**v,completion='...') for v in source]
    check(generated,source)
    with pytest.raises(ValueError):
        check(generated[::-1],source)
    with pytest.raises(ValueError):
        check([generated[0]]*4,source)
    with pytest.raises(ValueError):
        check(generated[:-1],source)


class Translator:
    def translate(self,texts,**kwargs):
        return [s+'!' for s in texts]


class Encoder:
    def encode(self,text):
        r=np.zeros(384,dtype=np.float32)
        r[len(text)%384]=1
        return r


def test_restart_and_alignment(tmp_path):
    entries={'a':['aa','bbb','x']*100,'b':[str(i) for i in range(350)]}
    translated,stats=translate(entries,tmp_path,'de',Translator())
    assert stats['unique']==353
    assert translated['a']==['aa!','bbb!','x!']*100
    assert translate(entries,tmp_path,'de',None)[0]==translated
    with pytest.raises(ValueError):
        translate({'a':['changed']},tmp_path,'de',None)
    inputs=translated['a']+translated['b']
    arrays,stats=embed(inputs,tmp_path,Encoder())
    assert stats['rows']==650
    assert stats['unique']==353
    restored,_=embed(inputs,tmp_path,None)
    np.testing.assert_array_equal(restored,arrays)
    np.testing.assert_array_equal(arrays.argmax(1),[len(s) for s in inputs])
    with pytest.raises(ValueError):
        embed(['changed'],tmp_path,None)
