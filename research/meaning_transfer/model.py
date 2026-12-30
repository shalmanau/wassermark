"""Specialize the same small BERT to rank context-specific substitutions."""
from research.meaning_ranking.net import Ranker,tokenizer,torch


def batch(tok,records,device):
    texts=[' '.join([l,u,r]).strip() for l,u,r,v in records]
    options=[v for l,u,r,v in records]
    spans=[(len(l)+(1 if l else 0),len(l)+(1 if l else 0)+len(u)) for l,u,r,v in records]
    z=tok(texts,options,return_offsets_mapping=True,return_token_type_ids=True,
          padding=True,truncation=False,return_tensors="pt")
    x=z['offset_mapping']
    pos=torch.tensor(spans,dtype=torch.long)
    area=(((x[:,:,0]<pos[:,1:2])&(x[:,:,1]>pos[:,0:1]))|(z.token_type_ids==1)).long()
    head=torch.tensor([int(len(u.split())+len(v.split())>2) for l,u,r,v in records])
    return tuple(v.to(device) for v in (z.input_ids,z.attention_mask,area,head))


def compare(net,tok,rows,device):
    z=net(*batch(tok,[a for a,b in rows]+[b for a,b in rows],device))
    return z[:len(rows)]-z[len(rows):]
