"""Network-free tests of the common Qwen2.5 / Fast-dLLM v2 adapter."""
from types import SimpleNamespace
import pytest
import torch

from wassermark.qwen25 import (
    Qwen25, attention, padding_plan, take_slots, visible, MASK, PAD, END, START, BLOCK
)


def test_padding_and_block_visibility():
    prompts=[[11]*n for n in (1,31,32,33,57,79,96)]
    ids,past,pads,ends=padding_plan(prompts,48,'cpu')
    assert past==96 and ids.shape[1]%BLOCK==0
    assert (pads%BLOCK==0).all()
    mask,positions=attention(pads,64,64)
    assert mask.shape==(7,1,64,128)
    for i,seq in enumerate(prompts):
        assert ids[i,pads[i]:ends[i]].tolist()==seq
        assert torch.all(ids[i,:pads[i]]==PAD)
        assert torch.all(ids[i,ends[i]:]==MASK)
        assert positions[i,32]==96-pads[i]
        assert mask[i,0,31,96]==False
        assert mask[i,0,32,127]==True
    assert not mask[0,0,32,:96].any()
    assert mask[-1,0,0,:96].all()


@pytest.mark.parametrize('bad',[[],[[]],[[MASK]],[[10,MASK]]])
def test_bad_prompt(bad):
    with pytest.raises(ValueError):
        padding_plan(bad,5,'cpu')


def test_confident_selection():
    logits=torch.zeros((3,4,END+30))
    logits[...,MASK]=1e6
    logits[...,START]=1e5
    logits[0,1,4]=20
    logits[0,2,14]=25
    logits[1,2,9]=2
    mask=torch.tensor([[False,True,True,True],[False,True,True,False],[False]*4])
    ids,take=take_slots(logits,mask,.9)
    assert ids[take].tolist()==[4,14,9]
    assert take.sum(-1).tolist()==[2,1,0]
    with pytest.raises(ValueError):
        take_slots(logits,mask,1.1)


def test_visible_stops_exactly_once():
    assert visible(torch.tensor([[1,2,END,9],[3,PAD,MASK,10],[4,2,9,13]]))==[[1,2],[3],[4,2,9,13]]
    with pytest.raises(RuntimeError):
        visible(torch.tensor([[2,MASK,END]]))


def test_cache_purity_and_pad_equivariance():
    from transformers import Qwen2Config,Qwen2ForCausalLM
    torch.manual_seed(100)
    conf=Qwen2Config(vocab_size=97,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                     num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=512)
    conf._attn_implementation='sdpa'
    net=Qwen25(Qwen2ForCausalLM(conf),None,'fast')
    x=torch.randint(0,97,(1,64))
    cols=torch.tensor([0,5,21])
    z=torch.zeros(1,dtype=torch.long)
    normal,_=net.block_logits(x,z,cols+32)
    padded,_=net.block_logits(torch.cat((x[:,:32],x),dim=-1),z+32,cols+64)
    torch.testing.assert_close(padded,normal)
    prefix,cache=net.block_logits(x[:,:32],z,cols,update=True)
    for _ in range(2):
        second,_=net.block_logits(x[:,32:],z,cols,cache=cache)
        torch.testing.assert_close(second,normal)
        assert cache.get_seq_length()==32
    # Evidence that the second block cannot change a first-block output.
    altered=x.clone()
    altered[:,32:]=2
    first,_=net.block_logits(altered,z,cols)
    torch.testing.assert_close(first,prefix)
    assert cache.get_seq_length()==32
    # Later input *inside* the second block can change its first output.
    altered=x.clone()
    altered[:,-3:]=4
    other,_=net.block_logits(altered,z,cols+32)
    assert not torch.allclose(other[:,0],normal[:,0])
    with pytest.raises(ValueError):
        net.block_logits(x[:,1:],z,cols)


def test_independent_stopping_and_boundary_seed():
    class Scripted(Qwen25):
        def __init__(self):
            self.family='fast'
            self.device=torch.device('cpu')
            self.model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=256))

        def block_logits(self,ids,padding,positions,*,cache=None,update=False):
            past=0 if cache is None else cache
            # At the boundary, finalize() uses the last position in the old block.
            target=past+positions[None,:]+1-padding[:,None]
            labels=torch.where(target>=torch.tensor([34,39,65,41])[:,None],END,42)
            logits=torch.full((*labels.shape,END+1),-20.)
            logits.scatter_(2,labels[:,:,None],10)
            return logits,past+ids.size(1) if update else cache

    prompts=[[3]*n for n in (31,32,41,12)]
    out,calls=Scripted().sample_fast(prompts,max_new_tokens=26)
    assert out==[[42]*n for n in (3,7,24,26)]
    assert calls>1
