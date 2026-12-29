"""Tradeoff for S30e's 16-bit registered books. No simulation or new models."""
from __future__ import annotations

import json
from fractions import Fraction as F
from statistics import mean
import time

from wassermark import grammar_verb as gv

from .balance_trials import prepared
from .frontier import Book,optimize
from .pilot import HERE,fixed_file

LOSS=(0,1,2,3,4,5,None)


def inputs():
    source=json.loads((HERE/"balance_trials.json").read_bytes())["records"]
    ref=[r for r in source if r["mode"]=="diverse" and r["bits"]==16]
    assert len(ref)==16
    books=[]
    free=[]
    for r in ref:
        i=r["seed"]-953001
        assert i%3==2
        from numpy.random import default_rng
        data=default_rng([953003,i]).bytes(2)
        sender=gv.Exercise(gv.Key.demo(r["seed"]),mode="diverse")
        _,scores,plan=prepared(sender,gv.ge.message(data),39)
        book=Book(plan.groups,scores)
        assert plan.k==r["eligible"] and book.a==r["observed"]["issued"]
        assert book.project(F(2)).merit==F(r["observed"]["best"]["merit"]["exact"])
        assert book.project(F(0)).collision==F(1,plan.k)
        books.append(book)
        free.append(Book(plan.groups,scores,free=True))
    return ref,books,free


def serialize(solution):
    return dict(target=str(solution.target),lam=str(solution.lam),merit=str(solution.merit),
                collision=str(solution.collision),risk=float(solution.collision),
                score=float(solution.merit),
                distributions=[[str(z) for z in p.masses] for p in solution.points])


def calculate():
    ref,books,free=inputs()
    best_score=mean(b.project(F(2)).merit for b in books)
    baseline=mean(F(row["observed"]["best"]["collision"]["exact"]) for row in ref)
    minimum=mean(b.project(F()).merit for b in books)
    frontier={}
    for loss in LOSS:
        label="free_score" if loss is None else str(loss)
        level=best_score-loss if loss is not None else minimum
        solved=optimize(books,level)
        frontier[label]=serialize(solved)
        print(label,"score",float(solved.merit),"risk",float(solved.collision),
              "relative",float(solved.collision/baseline))
    solved=optimize(books,best_score-2)
    independent=[optimize([b],b.project(F(2)).merit-2) for b in books]
    no_offer=optimize(free,best_score-2)
    share=min(F(1),2/(best_score-minimum))
    upper=[]
    for row in ref:
        weights=row["observed"]["best"]
        local=row["observed"]["balanced"]
        mixture=[(1-share)*F(a,weights["denominator"])+share*F(b,local["denominator"])
                 for a,b in zip(weights["numerator"],local["numerator"],strict=True)]
        upper.append(sum(x*x for x in mixture))
    lower=no_offer.collision
    cutoff=baseline*F(4,5)
    print("baseline",float(baseline),"cutoff",float(cutoff),
          "simplex",float(lower),"optimal",float(solved.collision),"mixture",float(mean(upper)),
          "individual",float(mean(z.collision for z in independent)))
    assert lower<=solved.collision<=min(mean(upper),mean(z.collision for z in independent))
    return dict(seeds=[r["seed"] for r in ref],maximum_score=str(best_score),
                best_rule=str(baseline),cutoff=str(cutoff),possible=solved.collision<=cutoff,
                mixture_weight=str(share),mixture_risk=str(mean(upper)),frontier=frontier,
                unconstrained=serialize(no_offer),individual=[serialize(s) for s in independent],
                individual_mean=str(mean(z.collision for z in independent)))


if __name__=="__main__":
    start=time.process_time()
    outputs=calculate()
    print("CPU",time.process_time()-start)
    fixed_file(HERE/"frontier.json",outputs)
