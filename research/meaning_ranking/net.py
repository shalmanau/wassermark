"""RuBERT localized fluency ranking, two heads. No generation or message access."""
import torch
from torch import nn
from transformers import BertModel,BertTokenizerFast


class Ranker(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.bert = BertModel.from_pretrained(base,add_pooling_layer=False,
                local_files_only=True,use_safetensors=True,trust_remote_code=False)
        self.bert.embeddings.requires_grad_(False)
        dim=self.bert.config.hidden_size
        self.classifier=nn.Sequential(nn.LayerNorm(2*dim),nn.Linear(2*dim,192),nn.GELU(),
                                      nn.Dropout(.10),nn.Linear(192,2))

    def forward(self,ids,mask,area,head):
        x=self.bert(input_ids=ids,attention_mask=mask,token_type_ids=area).last_hidden_state
        weights=area.unsqueeze(-1).float()
        y=(x*weights).sum(dim=1)/weights.sum(dim=1).clamp(min=1)
        features=torch.cat([x[:,0],y],-1)
        return self.classifier(features).gather(1,head[:,None]).squeeze(1).float()

    def save(self,path):
        from safetensors.torch import save_file
        save_file({n:p.detach().cpu().contiguous() for n,p in self.named_parameters() if p.requires_grad},str(path))

    def restore(self,path):
        from safetensors.torch import load_file
        data=load_file(str(path))
        names={n for n,p in self.named_parameters() if p.requires_grad}
        if set(data)!=names:
            raise ValueError('incompatible ranking model')
        self.load_state_dict(data,strict=False)


def tokenizer(base):
    return BertTokenizerFast.from_pretrained(base,local_files_only=True,trust_remote_code=False)


def batch(tok,records,device):
    views = [(s,a,b,k) for s,t,a,b,c,d,k in records]+[(t,c,d,k) for s,t,a,b,c,d,k in records]
    enc=tok([r[0] for r in views],return_offsets_mapping=True,return_token_type_ids=False,
            padding=True,truncation=False,return_tensors="pt")
    spans=enc["offset_mapping"]
    pos=torch.tensor([v[1:] for v in views],dtype=torch.long)
    area=((spans[:,:,0]<pos[:,1:2])&(spans[:,:,1]>pos[:,0:1])).long()
    if not area.sum(dim=1).min():
        raise ValueError('empty focus')
    return tuple(x.to(device) for x in (enc.input_ids,enc.attention_mask,area,pos[:,2]))


def logits(net,tok,rows,device):
    scores=net(*batch(tok,rows,device))
    return scores[:len(rows)]-scores[len(rows):]
