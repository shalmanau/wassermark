"""Fixed sentence translator used in both environments."""

def render(net,s):
    tokens=net.src.encode(' '.join(s.split()),out_type=str)+['</s>']
    if len(tokens)<=510:
        result=net.model.translate_batch([tokens],beam_size=net.beams,max_batch_size=1,
                      max_input_length=0,max_decoding_length=510,return_end_token=True)[0].hypotheses[0]
        if result and result[-1]=='</s>':
            return ' '.join(net.tgt.decode(result[:-1]).split())
    # No truncation. Split a long or degenerate sentence deterministically.
    parts=s.split()
    if len(parts)<2:raise RuntimeError('translation could not be completed')
    mid=len(parts)//2
    boundaries=[j for j in range(1,len(parts)) if parts[j-1].endswith((',',':',';','—'))
                and len(parts)*.25<=j<=len(parts)*.75]
    k=min(boundaries,key=lambda j:abs(j-mid)) if boundaries else mid
    return render(net,' '.join(parts[:k]))+' '+render(net,' '.join(parts[k:]))
