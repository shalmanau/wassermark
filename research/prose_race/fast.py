"""P8c. Fast-dLLM production-shaped CPU sampler with grouped canonical races."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import resource
import time

import numpy as np
from scipy.special import softmax
import torch

from wassermark import qwen25 as fast
from wassermark.live_diffusion import _cancel, _load, _prompt
from wassermark.projected_race import ProjectedRace
from wassermark.wordcode import lexical_text

ROOT = Path(__file__).resolve().parent
PROMPTS = "4793eb1f7ab7ac8c2a5d216e33fe23e826fd95b28444b0067f050f2c22445075"
LIMIT, SUBBLOCK, TOP, THRESHOLD = 160, 8, 64, .55


def temperature(confidence, available):
    return .5+.4*min(1., max(0., (.9-confidence)/.35)) if available else .5


def choose(rng, probabilities):
    return min(len(probabilities)-1, int(np.searchsorted(np.cumsum(probabilities),
                                                        rng.random(), side="right")))


def no_cancel():
    return False


def no_progress(fraction, text):
    return None


class Decision:
    """Track only the rows already sampled in this answer, never across users."""
    def __init__(self, reader, mode, bit, seed, *, max_temperature=.9):
        if mode not in ('marked', 'plain', 'raw') or bit not in (0, 1):
            raise ValueError("Invalid trial settings")
        self.reader, self.mode, self.bit = reader, mode, bit
        self.max_temperature = max_temperature
        self.rng = np.random.default_rng(seed)
        self.races = {}
        self.log = {}

    def classes(self, prefix, ids, picked):
        if self.mode == 'raw':
            return len(prefix), [int(i) if i < fast.PAD else None for i in ids]
        text = self.reader.tok.decode(prefix)
        if '\ufffd' in text:
            return None, []
        encoded = self.reader.ids(text)
        n = len(encoded)
        row = self.reader.address(encoded)
        if row in self.races:
            return None, []
        def continuation(ix):
            if ix >= fast.PAD:
                return None
            piece = self.reader.tok.decode([int(ix)])
            if '\ufffd' in piece:
                return None
            after = self.reader.ids(text+piece)
            if len(after) <= n or after[:n] != encoded:
                return None
            return int(after[n])
        value = continuation(ids[picked])
        if value is None:
            return None, []
        return row, [value if j == picked else continuation(i) for j, i in enumerate(ids)]

    def select(self, position, prefix_ids, values, ids, confidence):
        ready = all(i < fast.PAD for i in prefix_ids)
        temp = min(self.max_temperature, temperature(confidence, ready))
        p = softmax(np.asarray(values, dtype=np.float64)/temp)
        picked = choose(self.rng, p)
        self.log[position] = (ready, temp, float(confidence))
        if self.mode == 'plain' or (not ready and self.mode != 'raw') or ids[picked] >= fast.PAD:
            return int(ids[picked])
        pos, classes = self.classes(prefix_ids, ids, picked)
        if pos is None:
            return int(ids[picked])
        if pos in self.races:
            raise RuntimeError("Unexpected key reuse")
        groups = defaultdict(list)
        for j, c in enumerate(classes):
            if c is not None and p[j] > 0:
                groups[c].append(j)
        if len(groups) < 2:
            return int(ids[picked])
        mass = {c: float(p[index].sum()) for c, index in groups.items()}
        def clock(c):
            u = self.reader.uniform(pos, c)
            return (-math.log(u) if self.bit else -math.log1p(-u))/mass[c]
        winner = min(groups, key=clock)
        ids_in = groups[winner]
        j = ids_in[choose(self.rng, p[ids_in]/mass[winner])]
        total = sum(mass.values())
        self.races[pos] = dict(raw=position, winner=winner, classes=len(groups),
                               eligible=total, winner_mass=mass[winner]/total)
        return int(ids[j])


class FastRace:
    def __init__(self, net, reader):
        self.net, self.reader = net, reader

    @torch.inference_mode()
    def sample(self, messages, *, mode, seed, bit, limit=LIMIT,
               progress=no_progress, cancelled=no_cancel, trace_path=None,
               left_only=False, max_temperature=.9):
        _cancel(cancelled)
        prompt, _ = _prompt(self.net.tokenizer, messages, False, prose=True)
        ids, past, pads, ends = fast.padding_plan([prompt], limit, self.net.device)
        offset = int(ends[0])
        coords = torch.arange(ids.size(1), device=ids.device)
        output = ids[0, offset:offset+limit]
        mark = Decision(self.reader, mode, bit, seed, max_temperature=max_temperature)
        trace = {}
        cache = None
        calls = 0

        def update():
            values = output.tolist()
            n = next((i for i, t in enumerate(values) if t >= fast.PAD), limit)
            done = n == limit or values[n] in (fast.END, fast.PAD)
            text = self.net.tokenizer.decode(values[:n]).rstrip('\ufffd').strip()
            progress(1. if done else min(.99, (limit-values.count(fast.MASK))/limit), text)
            _cancel(cancelled)
            return done

        def commit(scores, start):
            nonlocal calls
            calls += 1
            _cancel(cancelled)
            width = scores.size(1)
            absolute = list(range(start, start+width))
            stop = next((i for i, t in enumerate(output.tolist())
                         if t in (fast.PAD, fast.END)), limit)
            def open_slot(i):
                return offset <= i < offset+stop and int(ids[0, i]) == fast.MASK
            pending = torch.tensor([open_slot(i) for i in absolute], dtype=torch.bool)
            if not pending.any():
                return
            allowed = scores[0, :, :fast.END+1].float()
            allowed[:, fast.START] = -torch.inf
            confidence = allowed.softmax(-1).amax(-1)
            confidence.masked_fill_(~pending, -torch.inf)
            if left_only:
                chosen = torch.zeros_like(pending)
                chosen[torch.where(pending)[0][0]] = True
            else:
                chosen = confidence > THRESHOLD
                chosen[confidence.argmax()] = True
            rows = torch.where(chosen & pending)[0]
            vals, choices = allowed[rows].topk(TOP)
            for rid, v, indices in zip(rows.tolist(), vals.numpy(), choices.numpy(), strict=True):
                i = absolute[rid]
                prefix = output[:i-offset].tolist()
                if fast.PAD in prefix or fast.END in prefix:
                    break
                token = mark.select(i-offset, prefix, v, indices, float(confidence[rid]))
                if trace_path is not None:
                    trace[i-offset] = (calls, v.copy(), indices.copy())
                ids[0, i] = token
                if token in (fast.PAD, fast.END):
                    break

        def finalize(start, end):
            nonlocal cache
            _cancel(cancelled)
            pos = coords[end-start-1:end-start]
            scores, cache = self.net.block_logits(ids[:, start:end], pads, pos, cache=cache, update=True)
            commit(scores, end)
            return update()

        def run():
            if past and finalize(0, past):
                return
            for start in range(past, ids.size(1), fast.BLOCK):
                block = ids[:, start:start+fast.BLOCK]
                for j in range(0, fast.BLOCK, SUBBLOCK):
                    positions = (coords[j:j+SUBBLOCK]-1).clamp_min(0)
                    view = block[:, j:j+SUBBLOCK]
                    for _ in range(SUBBLOCK):
                        if not (view == fast.MASK).any():
                            break
                        _cancel(cancelled)
                        scores, _ = self.net.block_logits(block, pads, positions, cache=cache)
                        commit(scores, start+j)
                        if update():
                            return
                if start+fast.BLOCK < ids.size(1) and finalize(start, start+fast.BLOCK):
                    return
            raise RuntimeError("Incomplete Fast-dLLM output")

        progress(0., "")
        run()
        seq = fast.visible(output[None])[0]
        text = self.net.tokenizer.decode(seq).strip()
        n = len(seq)
        if any(i not in mark.log for i in range(n)):
            raise ValueError("Missing commitment")
        coded = self.reader.ids(text)
        result = self.reader.detect(text)
        if result != self.reader.detect(lexical_text(text)):
            raise ValueError("Retyped result differs")
        used = [(i, r) for i, r in mark.races.items() if r['raw'] < n]
        visible = [mark.log[i] for i in range(n)]
        if trace_path is not None:
            path = Path(trace_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path,
                  step=np.array([trace[i][0] for i in range(n)], dtype=np.int16),
                  logits=np.array([trace[i][1] for i in range(n)], dtype=np.float32),
                  ids=np.array([trace[i][2] for i in range(n)], dtype=np.int32),
                  ready=np.array([x[0] for x in visible], dtype=bool),
                  temperature=np.array([x[1] for x in visible], dtype=np.float64),
                  confidence=np.array([x[2] for x in visible], dtype=np.float32))
        return dict(text=text, n_tokens=n, calls=calls, at_limit=n == limit, **result,
                    matched=bool(result['p'] <= .01 and result['guess'] == bit),
                    matched_strict=bool(result['p'] <= .001 and result['guess'] == bit),
                    active=sum(x[0] for x in visible), races=len(used),
                    retained=self.reader.matches(coded, {i: r['winner'] for i, r in used}),
                    classes=sum(r['classes'] for _, r in used),
                    sum_temperature=sum(x[1] for x in visible),
                    sum_confidence=sum(x[2] for x in visible), broken='\ufffd' in text)


def memory():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def snapshot(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def run(net, out, *, load_seconds=None, modes=('marked', 'plain'), seed_base=10500,
        key_number=2027, trace_directory=None, local=False):
    file = ROOT/'prompts.json'
    if hashlib.sha256(file.read_bytes()).hexdigest() != PROMPTS:
        raise ValueError("Unexpected prompts")
    prompts = json.loads(file.read_text())
    out.mkdir(exist_ok=True, parents=True)
    key = np.random.default_rng([8, key_number]).bytes(32)
    if local and 'raw' in modes:
        raise ValueError("Raw control indexes absolute positions only")
    from wassermark.local_race import LocalRace
    reader = LocalRace if local else ProjectedRace
    adapter = FastRace(net, reader(net.tokenizer, key))
    rows = []
    for i in range(1, len(prompts), 2):
        j = i//2
        for mode in modes[::1 if j % 2 == 0 else -1]:
            name = out/f'{i:02}-{mode}.json'
            fixed = dict(index=i, bit=1-j%2, mode=mode, seed=seed_base+i, public_key_number=key_number)
            if local:
                fixed['local_version'] = LocalRace.version
            if name.exists():
                row = json.loads(name.read_text())
                if row.get('local_version') != fixed.get('local_version') or any(row[k] != v for k, v in fixed.items()):
                    raise ValueError("Existing row has different settings")
            else:
                start, c = time.monotonic(), time.process_time()
                trace_path = (None if trace_directory is None else
                              trace_directory/f'{i:02}-{mode}.npz')
                sample = adapter.sample([dict(role='user', content=prompts[i])],
                                        mode=mode, bit=fixed['bit'], seed=fixed['seed'],
                                        trace_path=trace_path)
                row = dict(**fixed, **sample, wall=time.monotonic()-start, cpu=time.process_time()-c,
                           peak_kib=memory())
                snapshot(name, row)
            rows.append(row)
            print(i, mode, row['n_tokens'], row['calls'], row['races'], row['retained'],
                  round(row['wall'], 2), round(row['p'], 6), int(row['matched']), flush=True)
    perm = np.random.default_rng(74471).permutation(len(rows))
    review = [dict(trial=j, prompt=prompts[rows[ix]['index']], text=rows[ix]['text'])
              for j, ix in enumerate(perm)]
    snapshot(out/'blind.json', review)
    info = dict(rows=[{k: v for k, v in row.items() if k != 'text'} for row in rows],
                load_seconds=load_seconds, threads=torch.get_num_threads(), torch=torch.__version__,
                peak_kib=memory(), prompts_sha256=PROMPTS)
    snapshot(out/'measurements.json', info)
    print('completed', len(rows), 'rows', info['peak_kib'], 'KiB', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--trace-directory', type=Path)
    p.add_argument('--raw-only', action='store_true')
    p.add_argument('--local', action='store_true')
    p.add_argument('--seed-base', type=int, default=10500)
    p.add_argument('--key-number', type=int, default=2027)
    args = p.parse_args()
    torch.set_num_threads(1)
    start = time.monotonic()
    net = _load(args.models/'Fast_dLLM_v2_1.5B')
    run(net, args.out, load_seconds=time.monotonic()-start, trace_directory=args.trace_directory,
        modes=('raw',) if args.raw_only else ('marked', 'plain'),
        seed_base=args.seed_base, key_number=args.key_number, local=args.local)
