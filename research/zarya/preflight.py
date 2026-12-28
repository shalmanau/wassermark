"""Reconcile Zarya-4B metadata before any 4B model transfer."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import Qwen3ForCausalLM

from wassermark.zarya import SOURCES, backbone_config


def inspect(config, header):
    source = SOURCES['Zarya-4B']
    if hashlib.sha256(config).hexdigest() != source['files']['config.json']:
        raise ValueError('Unverified config file')
    data = json.loads(config)
    cfg = backbone_config(data)
    with torch.device('meta'):
        net = Qwen3ForCausalLM(cfg)
    expected = {'backbone.'+k: v for k, v in net.state_dict().items() if k != 'lm_head.weight'}
    index = json.loads(header)
    index.pop('__metadata__', None)
    if set(expected) != set(index):
        raise ValueError('Unexpected Zarya-4B names')
    offset = 0
    for name in sorted(index, key=lambda n: index[n]['data_offsets'][0]):
        value = index[name]
        ref = expected[name]
        end = offset + ref.numel()*2
        if (value['dtype'] != 'BF16' or value['shape'] != list(ref.shape)
                or value['data_offsets'] != [offset, end]):
            raise ValueError(f'Inconsistent tensor metadata: {name}')
        offset = end
    if offset + 8 + len(header) != 8_044_985_664:
        raise ValueError('Unexpected checkpoint length')
    return dict(revision=source['revision'], sizes=[len(config), len(header)],
                header_sha256=hashlib.sha256(header).hexdigest(),
                listed_layer_types='layer_types' in data, full_layers=len(cfg.layer_types),
                tensors=len(index), parameters=offset//2, weight_bytes=offset)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config', type=Path)
    p.add_argument('header', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    report = inspect(args.config.read_bytes(), args.header.read_bytes())
    print(report)
    args.out.write_text(json.dumps(report, indent=2)+'\n')
