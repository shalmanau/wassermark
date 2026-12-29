"""Small prime-field evaluation codes for the unordered event carrier.

The last coordinate of the [24,16] code is the highest coefficient. That
code stores sixteen base-18 digits systematically inside F23. See
research/aligned_entities/DECODE.md for unique decoding with missing rows.
"""
from functools import lru_cache

PRIME=(0,0,79,53,37,31,23,23,23)
INSERT_PRIME=(0,0,41,29,*PRIME[4:])
DIM=(0,0,3,5,7,9,11,13,16)
SIZES=tuple((256**(n+1)-1)//255 for n in range(9))


def evaluate(f,x,p):
    y=0
    for a in reversed(f):
        y=(y*x+a)%p
    return y


def interpolate(points,p):
    """Newton interpolation, returning coefficients in ascending order."""
    xs=[x for x,_ in points]
    a=[y for _,y in points]
    k=len(xs)
    for j in range(1,k):
        for i in range(k-1,j-1,-1):
            a[i]=(a[i]-a[i-1])*pow(xs[i]-xs[i-j],-1,p)%p
    for j in range(k-2,-1,-1):
        for i in range(j,k-1):
            a[i]=(a[i]-xs[j]*a[i+1])%p
    return tuple(a)


def word(f,n,fields=PRIME):
    p=fields[n]
    if n==8:
        return tuple(evaluate(f,t,p) for t in range(23))+(f[-1],)
    return tuple(evaluate(f,t,p) for t in range(3*n))


def encode(n,slot,fields=PRIME):
    if not 2<=n<=8 or not 0<=slot<SIZES[n]:
        raise ValueError("Invalid event slot")
    digit=[]
    for _ in range(DIM[n]):
        slot,a=divmod(slot,18 if n==8 else fields[n])
        digit.append(a)
    if slot:
        raise ArithmeticError("Message is too long")
    f=interpolate(list(enumerate(digit)),23) if n==8 else digit
    return word(f,n,fields)


def _solution(rows,p):
    """Solve a consistent rectangular system. Free variables are set to zero."""
    cols=len(rows[0])-1
    pivots=[]
    for c in range(cols):
        i=len(pivots)
        q=next((k for k in range(i,len(rows)) if rows[k][c]%p),None)
        if q is None:
            continue
        rows[i],rows[q]=rows[q],rows[i]
        scale=pow(rows[i][c],-1,p)
        pivot=[(v*scale)%p for v in rows[i][c:]]
        rows[i][c:]=pivot
        for row in rows[i+1:]:
            b=row[c]
            if b:
                row[c:]=[(v-b*w)%p for v,w in zip(row[c:],pivot,strict=True)]
        pivots.append(c)
    if any(row[-1]%p for row in rows[len(pivots):]):
        return None
    x=[0]*cols
    for i in range(len(pivots)-1,-1,-1):
        c=pivots[i]
        row=rows[i]
        x[c]=(row[-1]-sum(row[j]*x[j] for j in range(c+1,cols)))%p
    return x


@lru_cache(maxsize=1024)
def _powers(x,p,k):
    return [pow(x,j,p) for j in range(k)]


def _finite(points,k,p):
    if len(points)<k:
        return None
    radius=(len(points)-k)//2
    f=interpolate(points[:k],p)
    if sum(evaluate(f,x,p)!=y for x,y in points[k:])<=radius:
        return f
    if radius==0:
        return None
    # Q(x) - y (E(x) - x^radius) = y x^radius
    rows=[]
    for x,y in points:
        powers=_powers(x,p,k+radius)
        rows.append(powers+[(-y*z)%p for z in powers[:radius]]+[y*powers[radius]%p])
    sol=_solution(rows,p)
    if sol is None:
        return None
    q=sol[:k+radius]
    e=sol[k+radius:]+[1]
    f=[0]*k
    for j in range(k-1,-1,-1):
        v=q[j+radius]
        f[j]=v
        for i,a in enumerate(e):
            q[i+j]=(q[i+j]-v*a)%p
    if any(q) or sum(evaluate(f,x,p)!=y for x,y in points)>radius:
        return None
    return tuple(f)


def recover(n,votes,fields=PRIME):
    """All valid slot candidates after dropping all conflicting coordinate votes."""
    p=fields[n]
    k=DIM[n]
    points=[]
    high=None
    for t,y in enumerate(votes):
        if y is None:
            continue
        if n==8 and t==23:
            high=y
        else:
            points.append((t,y))
    if len(points)+(high is not None)<k:
        return ()
    possible=[]
    if high is not None:
        reduced=[(x,(y-high*pow(x,k-1,p))%p) for x,y in points]
        f=_finite(reduced,k-1,p)
        if f is not None:
            possible.append(f+(high,))
    f=_finite(points,k,p)
    if f is not None and f not in possible:
        possible.append(f)
    result=[]
    for f in possible:
        ys=word(f,n,fields)
        digits,base=(ys[:16],18) if n==8 else (f,p)
        if max(digits)>=base:
            continue
        slot=0
        for d in reversed(digits):
            slot=slot*base+d
        if slot<SIZES[n]:
            result.append((slot,ys))
    return result
