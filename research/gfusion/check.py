"""Small CPU equivalence checks for the D4 adapter. No checkpoint is opened."""
import argparse
import json
import math
from pathlib import Path

import torch
import transformers
from transformers import DeepseekV3Config, DeepseekV3ForCausalLM, DynamicCache

from research.gfusion.core import block_forward, inspect_data, install, reveal


def tiny_config():
    cfg = DeepseekV3Config(
        vocab_size=96, hidden_size=32, intermediate_size=64, moe_intermediate_size=8,
        num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=2,
        n_routed_experts=4, n_shared_experts=1, first_k_dense_replace=1, n_group=1,
        topk_group=1, num_experts_per_tok=2, kv_lora_rank=16, q_lora_rank=None,
        qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=16,
        max_position_embeddings=512, bos_token_id=1, eos_token_id=2,
        rope_scaling={'type': 'yarn', 'factor': 8., 'original_max_position_embeddings': 64,
                      'mscale': 1., 'mscale_all_dim': 1.})
    cfg._attn_implementation = 'eager'
    return cfg


def tiny(seed=416):
    cfg = tiny_config()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        ref = DeepseekV3ForCausalLM(cfg)
        # Some transformers versions do not explicitly initialize expert routers.
        with torch.no_grad():
            for n, p in ref.named_parameters():
                if n.endswith('mlp.gate.weight'):
                    p.normal_(0, .1)
        with torch.device('meta'):
            copy = DeepseekV3ForCausalLM(cfg)
        return install(copy, ref.state_dict())


@torch.inference_mode()
def check_blocks(net):
    rng = torch.Generator().manual_seed(416)
    ids = torch.randint(3, 95, size=(1, 24), generator=rng)
    cache = DynamicCache(config=net.config)
    worst, disagreements, size, sensitivity = 0., 0, 0, 0.
    block = 4
    for start in range(0, ids.shape[1], block):
        end = start + block
        order = torch.arange(end) // block
        future = order[None, :] > order[:, None]
        full_mask = torch.zeros((1, 1, end, end)).masked_fill(future, float('-inf'))
        for masked in (True, False):
            buf = ids[:, :end].clone()
            if masked:
                buf[0, start+1:end] = 95
            reference = net(input_ids=buf, attention_mask=full_mask,
                            use_cache=False).logits[:, -block:]
            got = block_forward(net, buf[:, -block:], cache, keep=False)
            if any(cache.get_seq_length(i) != start for i in range(len(net.model.layers))):
                raise AssertionError('Temporary KV escaped a denoising step')
            if not torch.isfinite(got).all() or not torch.isfinite(reference).all():
                raise FloatingPointError('Nonfinite test model')
            if masked:
                first = got[0, 0].clone()
            else:
                sensitivity = max(sensitivity, float((first - got[0, 0]).abs().max()))
            worst = max(worst, float((reference - got).abs().max()))
            disagreements += int((reference.argmax(-1) != got.argmax(-1)).sum())
            size += block
        block_forward(net, ids[:, start:end], cache, keep=True)
    if disagreements or worst > .001 or sensitivity <= 0:
        raise AssertionError((disagreements, worst, sensitivity))
    return dict(positions=size, disagreements=disagreements,
                maximum_logit_error=worst, future_token_effect=sensitivity)


def independently(block, logits, gamma, mask):
    """Slow reference without softmax kernels or batched sorting."""
    ranked = []
    for i, t in enumerate(block.tolist()):
        if t != mask:
            continue
        row = logits[i].tolist()
        row[mask] = float('-inf')
        best = max(range(len(row)), key=row.__getitem__)
        mass = [math.exp(v-row[best]) for v in row]
        z = sum(mass)
        entropy = sum(x/z*math.log(z/x) for x in mass if x)
        ranked.append((entropy, i, best))
    selected, budget = [], 0.
    for h, i, token in sorted(ranked):
        selected.append((i, token))
        budget += h
        if budget > gamma:
            break
    return selected


def check_schedule():
    rng = torch.Generator().manual_seed(417)
    tests, simultaneous = 0, 0
    for scale in (.3, 3., 7., 13.):
        for _ in range(20):
            logits = torch.randn((32, 96), generator=rng)*scale
            block = torch.where(torch.rand((32,), generator=rng) < .7, 95, 14)
            offsets, tokens = reveal(block, logits, gamma=.70, mask=95)
            expected = independently(block, logits, .70, 95)
            if list(zip(offsets, tokens)) != expected:
                raise AssertionError('Wrong entropy threshold crossing')
            tests += 1
            simultaneous += len(offsets) > 1
    return dict(tests=tests, simultaneous=simultaneous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = dict(torch=torch.__version__, transformers=transformers.__version__,
                  shapes=inspect_data(args.data)[-1],
                  cache=check_blocks(tiny()), schedule=check_schedule())
    args.out.write_text(json.dumps(report, indent=2)+'\n')
    print(args.out)


if __name__ == '__main__':
    main()
