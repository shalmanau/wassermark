"""S32b. Sharpen sufficient edit conditions by paying each observable incoming transition.

No changes to the watermark score, generation or ordinary reader. An optional
cap on the number of positive corrections per cut reduces worst-case work.
"""
from collections import defaultdict
from heapq import heappop, heappush

from wassermark.word_heads import Certificate, Head, MIN_WORDS, upper


def certify(reader, text, step_limit=None):
    if step_limit is not None and (not isinstance(step_limit,int) or step_limit<0):
        raise ValueError("the cap must be a nonnegative integer")
    words,rows=reader.rows(text)
    m=len(rows)
    score=list(map(reader.z,rows))
    total=sum(score)
    n=m-int(bool(m and rows[-1].whole))
    if words<MIN_WORDS:
        return Certificate(words,n,total,1.,1.,1.,1.)
    clean=upper(n,total)
    downward=defaultdict(int)
    upward=defaultdict(int)
    versions={}
    heap=[]

    def minimum(bridge, removed=None):
        # Candidates without suffix use have zero shift. Their unknown
        # transition contributes at least zero, regardless of earlier uses.
        best=0
        stash=[]
        seen=0
        while heap:
            d,j,h=heap[0]
            if d>=best:
                break
            if versions[h]!=j:
                heappop(heap)
                continue
            if h!=removed and (bridge is None or
                                (step_limit is not None and seen>=step_limit)):
                # d is no larger than any unevaluated d'+new transition.
                best=d
                break
            stash.append(heappop(heap))
            if h!=removed:
                new_score=reader.z(Head(bridge.token,bridge.count,h,True))
                best=min(best,d+new_score)
                seen+=1
        for item in stash:
            heappush(heap,item)
        return best

    candidates=[{}, {}, {}]

    def save(kind,nterms,lower):
        if lower<0:
            raise ArithmeticError("invalid lower bound")
        by_size=candidates[kind]
        if nterms not in by_size or lower<by_size[nterms]:
            by_size[nterms]=lower

    def incoming(j):
        return rows[j-1] if j and rows[j-1].whole else None

    for cut in range(m,-1,-1):
        loses_last=int(cut<m and rows[-1].whole)
        prev=incoming(cut)
        left=score[cut-1] if prev else 0
        save(2,m+1-loses_last,total-left+minimum(prev))

        if cut:
            j=cut-1
            prev=incoming(j)
            left=score[j-1] if prev else 0
            h=rows[j]
            after_cut=total-score[j]-left+downward[h.token]
            # Substitution with the same head preserves the incoming
            # transition. Its own successor is still unknown.
            same=total-score[j]
            different=after_cut+minimum(prev,h.token)
            save(1,m-loses_last,min(same,different))
            if cut<m and prev is not None:
                after_cut+=reader.z(Head(prev.token,prev.count,rows[cut].token,True))
            missing=loses_last if cut<m else int(prev is not None)
            save(0,m-1-missing,after_cut)

            if h.count:
                downward[h.token]+=reader.z(h,-1)-score[j]
            upward[h.token]+=reader.z(h,1)-score[j]
            versions[h.token]=j
            if upward[h.token]<0:
                heappush(heap,(upward[h.token],j,h.token))

    worst=[max(clean,max(upper(k,s) for k,s in case.items())) for case in candidates]
    if words==MIN_WORDS:
        worst[0]=1.
    return Certificate(words,n,total,clean,*worst)
