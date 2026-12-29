"""Model-free tensor and schedule checks, including early EOS before a hole."""
import numpy as np
import pytest
import torch

from research.fast_s63.order import arrays, priorities, single
from research.fast_s63.verify_order import verify
from research.trace_s49.steps import END, PAD, START


class Tiny:
    device = torch.device("cpu")

    def __init__(self, path):
        self.path=iter(path)

    def block_logits(self,ids,padding,positions,*,cache=None,update=False):
        assert ids.shape[0]==1 and ids.shape[1]%32==0
        idx,token=next(self.path)
        x=torch.full((1,len(positions),END+3),-50.)
        x[0,:,10:12]=0.
        if idx is not None:
            x[0,idx,token]=25.
        return x,cache


def result(arm,length,path):
    ids,trace,calls,failed=single(Tiny(path),[45]*length,732,arm)
    out={"ids":ids,"arm":arm,"decisions":len(trace),"forwards":calls,
         "failed":failed,"tokens":len(ids),"prompt_tokens":length,"capped":False,"seed":732}
    return out,arrays(trace)


@pytest.mark.parametrize('arm',["B","C"])
def test_hole_before_end(arm):
    # 61 tokens leave slots 29..31 in the last subblock.
    item,data=result(arm,61,[(None,None),(6,END),(7,21),(5,30)])
    rec=verify(item,data)
    assert item['ids']==[30]
    assert [s.ready for s in rec]==[False,False,True]
    assert [s.visible for s in rec]==[False,False,True]
    assert [s.slot for s in rec]==[1,2,0]
    assert [s.forward for s in rec]==[2,3,4]
    data['priorities'][0,6]=.01
    with pytest.raises(ValueError,match="most confident"):
        verify(item,data)


@pytest.mark.parametrize('arm',["B","C"])
def test_aligned_prompt_and_stop_token(arm):
    item,data=result(arm,64,[(0,END)])
    assert item['ids']==[] and item["forwards"]==1 and not item["failed"]
    assert verify(item,data)[0].slot==0
    data['boundary'][0]=False
    with pytest.raises(ValueError,match="boundary"):
        verify(item,data)


def test_native_special_mode_is_reported():
    item,data=result("C",64,[(0,PAD)])
    assert item["failed"]
    assert not verify(item,data)[0].visible
    item,data=result("C",64,[(0,START)])
    assert item["failed"] and verify(item,data)[0].selected is None


def test_native_vocab_and_author_order():
    scores=torch.zeros((3,END+5))
    scores[0,START]=80.
    scores[1,14]=25.
    scores[2,15]=60.
    ok=torch.tensor([True,True,False])
    loc,_,token=priorities(scores,ok,'B')
    assert (loc,token)==(1,14)
    loc,_,token=priorities(scores,ok,'C')
    assert (loc,token)==(0,START)
    with pytest.raises(ValueError):
        priorities(scores,ok,'X')


def test_record_tamper():
    item,data=result('B',64,[(0,END)])
    data['chosen'][0]=30
    with pytest.raises(ValueError,match="seeded sample"):
        verify(item,data)
    data['chosen'][0]=END
    data['logits'][0,0]=np.inf
    with pytest.raises(ValueError,match="nonfinite"):
        verify(item,data)


def test_close_fp32_reductions_need_large_slot_margin():
    from research.fast_s63.verify_order import confidence_ok
    assert confidence_ok([.6592056,.52517396],.659192)
    assert not confidence_ok([.6592056,.6592],.659192)
    assert not confidence_ok([.6592056,.01],.6591)
