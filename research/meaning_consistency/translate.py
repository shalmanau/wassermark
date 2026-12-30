"""One-thread S100 generation and teacher-forced scores on four source/target pairs."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from .records import PROJECT, checksum, summary, text_rows
from .scores import parts,signal_classes


EOS = '</s>'
LIMIT = 160


def timing(start):
    return {'seconds':round(time.perf_counter()-start[0],4),
            'cpu_seconds':round(time.process_time()-start[1],4)}


def now():
    return time.perf_counter(),time.process_time()


def batches(items, size):
    for i in range(0,len(items),size):
        yield i,items[i:i+size]


def generation(network, src, inputs, batch_size):
    sentences, cut = {}, []
    t = now()
    for i,group in batches(inputs,batch_size):
        outputs = network.translate_batch([src[x] for x in group], beam_size=1,
                                          max_input_length=0,max_decoding_length=LIMIT,
                                          return_end_token=True)
        for x,result in zip(group,outputs,strict=True):
            raw = result.hypotheses[0]
            if raw[-1] == EOS:
                raw = raw[:-1]
            else:
                assert len(raw) >= LIMIT-1
                cut.append(i)
            assert EOS not in raw
            sentences[x] = tuple(raw)
        if i % (batch_size*8)==0 and len(inputs)>100:
            print('translated',i+len(group),len(inputs),timing(t),flush=True)
    return sentences,cut,timing(t)


def evaluate(network, src, pairs, batch_size, *, token_scores=None):
    table={}
    t = now()
    for i,group in batches(pairs,batch_size):
        results = network.score_batch([src[x] for x,_ in group],[list(y) for _,y in group],
                                      max_input_length=0)
        for item, result in zip(group,results,strict=True):
            x,tokens = item
            expected = list(tokens)+[EOS]
            if result.tokens!=expected or len(result.log_probs)!=len(expected):
                raise ValueError(f'Unexpected target or EOS convention for pair {i}')
            table[item] = sum(result.log_probs)/len(result.log_probs)
            if token_scores is not None:
                token_scores[item] = list(result.log_probs)
        if i % (batch_size*16)==0 and len(pairs)>100:
            print('scored',i+len(group),len(pairs),timing(t),flush=True)
    return table,timing(t)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path, help='S91 directory or frozen S84 corpus.json')
    parser.add_argument('model', type=Path)
    parser.add_argument('tokenizers', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--batch',type=int,default=16)
    parser.add_argument('--dump',type=Path)
    parser.add_argument('--token-scores',type=Path,
                        help='For the separate S100-L follow-up, save per-token logs to scratch.')
    args=parser.parse_args()
    start=now()
    import ctranslate2
    import sentencepiece as spm

    conf = json.loads((args.model/'config.json').read_text())
    assert not conf['add_source_eos'] and not conf['add_source_bos'] and conf['eos_token']==EOS
    source = spm.SentencePieceProcessor(model_file=str(args.tokenizers/'source.spm'))
    target = spm.SentencePieceProcessor(model_file=str(args.tokenizers/'target.spm'))
    network = ctranslate2.Translator(str(args.model),compute_type='int8',device='cpu',
                                    intra_threads=1,inter_threads=1)
    if args.work.is_file():
        from .archive import restore
        rows = restore(args.work)
        input_data = dict(s84=checksum(args.work), edits=checksum(PROJECT/'edits.json'))
    else:
        rows = text_rows(args.work)
        input_data = {'judge.jsonl': checksum(args.work/'judge.jsonl')}
    all_strings = list(dict.fromkeys(t for r in rows for t in (r['s'],r['t'])))
    src = {s:source.encode(s,out_type=str)+[EOS] for s in all_strings}
    inputs = sorted(all_strings,key=lambda x:len(src[x]))
    startup=timing(start)

    outputs,cut,generation_time=generation(network,src,inputs,args.batch)
    visible = {v:' '.join(target.decode(list(v)).split()) for v in set(outputs.values())}
    unique = dict.fromkeys((f,outputs[t]) for r in rows for t in (r['s'],r['t'])
                           for f in (r['s'],r['t']))
    pairs=sorted(unique,key=lambda pair:(len(pair[1]),len(src[pair[0]])))
    token_scores = {} if args.token_scores else None
    table,score_time=evaluate(network,src,pairs,args.batch,token_scores=token_scores)
    records = [parts(r,outputs,table,visible) for r in rows]

    distinct=signal_classes(records,rows,outputs,visible)

    # Int8 output and score sensitivity to dynamic batch formation. No replacement.
    probe = all_strings[:16]
    again,cut_small,probe_generation=generation(network,src,probe,1)
    again_scores,probe_score=evaluate(network,src,[(t,outputs[t]) for t in probe],1)
    errors=[abs(value-table[item]) for item,value in again_scores.items()]
    checks=dict(n=len(probe), generation_changes=sum(again[t]!=outputs[t] for t in probe),
                visible_changes=sum(' '.join(target.decode(list(again[t])).split())!=visible[outputs[t]]
                                    for t in probe),
                max_mean_lp_change=max(errors), mean_abs_lp_change=sum(errors)/len(errors),
                truncated=len(cut_small), translation=probe_generation, scoring=probe_score)

    digests={p.name:checksum(p) for p in (args.model/'model.bin',
              args.model/'shared_vocabulary.json',args.model/'config.json',
              args.tokenizers/'source.spm',args.tokenizers/'target.spm')}
    digests.update(input_data)
    vocab = set(json.loads((args.model/'shared_vocabulary.json').read_text()))
    metadata = dict(translations=len(outputs),pairs=len(pairs),unique_targets=len(visible),
                    signal_classes=distinct,
                    truncated=len(cut),source_max=max(map(len,src.values())),
                    target_max=max(map(len,outputs.values())),
                    raw_unknown_source=sum(any(t not in vocab or t=='<unk>' for t in s) for s in src.values()),
                    unknown_target=sum('<unk>' in t for t in outputs.values()),
                    empty_target=sum(not visible[t] for t in outputs.values()),
                    output_digest=hashlib.sha256(json.dumps(list(outputs.items()),sort_keys=True).encode()).hexdigest())
    report = dict(inputs=digests, corpus=summary(rows), version=ctranslate2.__version__,
                  tokenizer=spm.__version__, batch=args.batch, max_tokens=LIMIT, metadata=metadata,
                  startup=startup, generation=generation_time, scoring=score_time,
                  probe=checks, total=timing(start), rows=records)
    args.report.write_text(json.dumps(report,separators=(',',':'))+'\n')
    if args.dump:
        data = [[r['id'],visible[outputs[r['s']]],visible[outputs[r['t']]]] for r in rows]
        args.dump.write_text(json.dumps(data,ensure_ascii=False)+'\n')
    if args.token_scores:
        data=[]
        for r in rows:
            x,y=r['s'],r['t']
            u,v=outputs[x],outputs[y]
            values=[token_scores[k] for k in ((x,u),(y,u),(x,v),(y,v))]
            data.append([r['id'],*values])
        args.token_scores.write_text(json.dumps(data,separators=(',',':'))+'\n')
    print(metadata,checks,report['total'],flush=True)


if __name__=='__main__':
    main()
