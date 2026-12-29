"""Secondary S50/S36 opportunity estimates after the complete S63-B packet."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from tokenizers import Tokenizer
from research.word_pivots.replay import simulate, REPEATS
from wassermark.lexical_pivot import Lexicon
from wassermark.pivot_sampling import Projection
from .archive import load_tokenizer
from .verify_order import collect, exposure, HERE, require


def opportunities(root,reference,model,reader):
    old=json.loads((HERE.parent/'word_pivots/conditional_fastcpu.json').read_bytes())
    require(old["repeats"]==REPEATS==256,"changed S50 configuration")
    baseline={row["id"]:row for row in old['rows']}
    tok=load_tokenizer(model)
    r=Tokenizer.from_file(str(reader))
    lexical,proj=Lexicon(r),Projection(r)
    result={name:dict(rows=[],totals=Counter()) for name in 'ABC'}
    for item,records in collect(root,reference,tok):
        arm=item['arm']
        target=result[arm]
        stats=exposure(tok,lexical,proj,item,records)
        q={}
        if arm in ('A','B') and not item["failed"]:
            replay=simulate(item,records,proj,lexical,'fastcpu' if arm=='A' else 's63-b')
            if arm=='A':
                require(replay==baseline[item["id"]],"S50 exact replication failed")
            q={prefix:{profile:counts for profile,counts in policies.items() if profile in ('S','H','W')}
               for prefix,policies in replay["probabilities"].items()}
        target['rows'].append(dict(id=item['id'],counts=stats,marker=q))
        target['totals'].update(stats)
    return result


def combined(scores,ratings=None):
    report={}
    for arm,group in scores.items():
        total=group["totals"]
        require(total["answers"]==len(group["rows"])==4, "incomplete packet")
        def average(outcome,denominator):
            return total.get(outcome,0)/total[denominator] if total.get(denominator) else None
        stats=dict(ready=average('ready_heads','words'),aligned=average('aligned_competitive','words'),
                   event_bits_per_word=average('event_entropy_bits','words'),
                   generator_bits_per_slot=average('generator_bits','tokens'),
                   reference_bits_per_slot=average('q_entropy_bits','tokens'),
                   greedy_kl_per_slot=average('mode_KL_to_q_nats','tokens'),
                   alternative_mass_per_win=average("other_mass_when_win","aligned_competitive"),
                   tokens_per_s=average("tokens","elapsed_s"))
        effective=Counter()
        for row in group['rows']:
            for length,terms in row['marker'].items():
                effective[length]+=1
                for rule,metrics in terms.items():
                    for alpha,measures in metrics.items():
                        for method in ('clean','worst'):
                            effective['/'.join((length,rule,alpha,method))]+=measures[method]
        stats['probabilities']={name:value/(REPEATS*effective[name.split('/')[0]])
                               for name,value in effective.items() if '/' in name}
        stats['eligible']={length:effective[length] for length in ('48','80','full')}
        if ratings:
            scores_by_question = []
            for row in group['rows']:
                name=arm+'-'+row['id']
                values=[person['rows'][name]['marks'] for person in ratings.values()]
                require(len(values)==2 and all(len(x)==5 for x in values),"two reviews needed")
                joint=''.join('1' if x==y=='1' else '0' for x,y in zip(*values,strict=True))
                scores_by_question.append(dict(id=row['id'],values=values,joint=joint))
            stats['quality']=scores_by_question
            stats['accepted']={c:sum(all(v['joint'][j]=='1' for j in req) for v in scores_by_question)
                               for c,req in dict(CF=(0,1),LER=(2,3,4),all=tuple(range(5))).items()}
            stats['accepted'].update({c:sum(z['joint'][i]=='1' for z in scores_by_question)
                                      for i,c in enumerate('CFLER')})
            stats['agreement']=sum(a==b for row in scores_by_question for a,b in zip(*row['values'],strict=True))
            stats['approved_by_rater']=[sum(z['values'][i]=='11111' for z in scores_by_question) for i in [0,1]]
        report[arm]=stats
    if ratings:
        a,b=report['A'],report['B']
        report['B_pass']=bool(b['accepted']['all']>=2 and b['accepted']['all']>a['accepted']['all']
                              and b['ready']>=.6 and b['event_bits_per_word']>=.5*a['event_bits_per_word'])
        ref=json.loads((HERE.parent/'trace_s49/quality_fastcpu.json').read_bytes())
        report['prior_A']=[]
        for row in report['A']['quality']:
            before=[ref[i]['rows']['fast-'+row['id']]['marks'] for i in ('1','2')]
            report['prior_A'].append(dict(id=row['id'],before=before,
                                        joint=''.join('1' if a==b=='1' else '0' for a,b in zip(*before,strict=True))))
    return report


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,sort_keys=True)+'\n')


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('ref',type=Path)
    cli.add_argument('model',type=Path)
    cli.add_argument('reader',type=Path)
    cli.add_argument('--join',action='store_true')
    cli.add_argument('--dest',type=Path,default=HERE)
    args=cli.parse_args()
    if args.join:
        data=json.loads((args.dest/'opportunity.json').read_bytes())
        ratings=json.loads((args.dest/'ratings.json').read_bytes())
        write(args.dest/'comparison.json',combined(data,ratings))
    else:
        data=opportunities(args.out,args.ref,args.model,args.reader)
        write(args.dest/'opportunity.json',data)
        for key,row in combined(data).items():
            print(key,{k:v for k,v in row.items() if k!='probabilities'})
