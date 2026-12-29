"""S15d. Diagnostic calculations only. No generator or reader is trained."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wassermark.walsh_clock import WEIGHTS

HERE = Path(__file__).parent
LEVELS = (.001,.01)
MESSAGES = 256


def convolve(w,p,n,errors):
    """The returned support begins at n * min(w), with unit increments."""
    a = np.bincount(w-w.min(),weights=p)
    total = 1+n*(len(a)-1)
    size = 1 << (total-1).bit_length()
    f = np.fft.rfft(a,size)
    x = np.fft.irfft(f**n,n=size)[:total]
    errors.append(max(abs(float(x.sum()-1)),-float(np.minimum(x,0.).sum())))
    if errors[-1] > 1.e-9:
        raise ArithmeticError("FFT normalization or negative mass outside tolerance")
    x = np.maximum(0.,x)
    return x/x.sum()


def pass_rule(w,base,alternative,n,errors,messages=MESSAGES):
    null = convolve(w,base,n,errors)
    alt = convolve(w,alternative,n,errors)
    tail = null[::-1].cumsum()[::-1]
    result = {}
    for alpha in LEVELS:
        ok = tail<=alpha/messages
        s = tail[ok]
        v = float(alt[ok].sum())
        bad = (messages-1)*s
        joint = float(alt[ok] @ (1-bad))
        second = float(alt[ok] @ ((messages-1)*(messages-2)/2*s**2))
        cutoff = int(n*min(w)+np.argmax(ok)) if ok.any() else None
        result[alpha] = dict(cutoff=cutoff,one=v,correct_lo=joint,
                             correct_hi=joint+second,gap=second)
    return result


def roc(null,alt,u):
    """Power of a test with descending score ordering and boundary coin."""
    left = np.r_[0.,null[::-1].cumsum()[:-1]]
    # Under FFT rounding, extreme cells can have zero estimated null mass
    # and positive alternative mass. Their status depends on the cutoff.
    mass = np.divide(u-left,null[::-1],out=(left<u).astype(float),where=null[::-1]>0.)
    return float(alt[::-1] @ np.clip(mass,0.,1.))


def oracle(base,alternative,n,grid,errors):
    """Bracket the randomized ROC with rounded and split likelihoods."""
    ratio = alternative/base
    x = np.log(ratio)*grid
    i = np.floor(x).astype(np.int64)
    lo,hi = np.exp(i/grid), np.exp((i+1)/grid)
    h = np.clip((ratio-lo)/(hi-lo),0.,1.)
    rounded = np.rint(x).astype(np.int64)
    bins = np.r_[i,i+1]
    lower = [convolve(rounded,v,n,errors) for v in (base,alternative)]
    split = [np.r_[base*(1-h),base*h],np.r_[base*(1-h)*lo,base*h*hi]]
    upper = [convolve(bins,v,n,errors) for v in split]
    return {alpha:[roc(*side,alpha/MESSAGES) for side in (lower,upper)] for alpha in LEVELS}


def row(pred,record,errors):
    info = record["means"]
    n = int(np.floor(info["units"]+.5))
    r = info["matched"]/info["units"]
    base = np.full(32,1./32)
    actual = np.asarray(pred["g_pmf"])
    mixed = r*actual+(1-r)*base
    envelope = r*np.asarray(pred["envelope"])+(1-r)*base
    w = pass_rule(WEIGHTS,base,mixed,n,errors)
    full = pass_rule(WEIGHTS,base,actual,n,errors)
    hit = r*pred["opt_tail"][-1]+(1-r)/32
    threshold = pass_rule(np.arange(2),np.array([31/32,1/32]),np.array([1-hit,hit]),n,errors)
    bounds = {name:{grid:oracle(base,p,n,grid,errors) for grid in (32,64)}
              for name,p in (("current",mixed),("outer",envelope))}
    out = {}
    for alpha in LEVELS:
        actual_count = record["reader"]["clean"][str(alpha)]["exact"]
        limits = {name:{grid:result[alpha] for grid,result in grids.items()}
                  for name,grids in bounds.items()}
        for name,grids in limits.items():
            low,high = grids[64]
            if low>high+1.e-7 or high-low>.02:
                raise ArithmeticError((name,n,low,high))
        forecast = w[alpha]["correct_lo"]
        out[alpha] = dict(weights=w[alpha],forecast_error=forecast-actual_count/16,
                          observed=actual_count,perfect_visibility=full[alpha]["correct_lo"],
                          threshold=threshold[alpha]["correct_lo"],np_limits=limits)
    return dict(n=n,r=r,levels=out)


def run():
    data = json.loads((HERE/"trajectory.json").read_text())
    reference = json.loads((HERE.parent/"walsh_clock/local.json").read_text())
    assert reference["sha256"]==data["sha256"] and reference["n"]==16
    assert data["beta"]["opt_tail"]==31/32
    errors,summary,rows = [],{},{}
    for name,pred in data["reports"]["test"].items():
        lengths = reference["by_bits"]["8"][name]["lengths"]
        rows[name] = {k:row(pred,v,errors) for k,v in lengths.items()}
    for a in LEVELS:
        vals = [(abs(d["levels"][a]["forecast_error"]),k,n)
                for k,group in rows.items() for n,d in group.items()]
        gaps = [hi-lo for group in rows.values() for d in group.values()
                for pair in d["levels"][a]["np_limits"].values() for lo,hi in [pair[64]]]
        summary[a]=dict(largest=max(vals),mae=float(np.mean([x for x,_,_ in vals])),
                        worst_bracket=max(gaps))
    return dict(worst_fft_error=max(errors),aggregates=summary,rows=rows)


if __name__=="__main__":
    result = run()
    print(result["worst_fft_error"],result["aggregates"])
    (HERE/"readout.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
