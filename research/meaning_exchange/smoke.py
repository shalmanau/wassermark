"""Check the first part of each treebank and both heads on CPU."""
from pathlib import Path
import sys
import torch
from research.meaning_ranking.net import tokenizer, Ranker, logits
from research.meaning_exchange.pairs import generate
ud,models=map(Path,sys.argv[1:3])
torch.manual_seed(156)
rows,val=generate(ud,models/'graph.json',160)
assert {r[6] for r in rows}=={0,1}
for a,b,i,j,k,l,_ in rows+val:
    assert a!=b and a[i:j] and b[k:l] and a[:i].strip()==b[:k].strip()
base=models/'tiny2'
tok=tokenizer(base)
net=Ranker(base)
margin=logits(net,tok,rows[:32],'cpu')
loss=torch.nn.functional.softplus(-margin).mean()
loss.backward()
assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
print('checked',len(rows),len(val),round(loss.item(),5))
