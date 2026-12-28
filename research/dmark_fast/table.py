"""One bit per directed pair. Same Bernoulli draws as the DMark configuration."""
from __future__ import annotations

import torch


class Packed:
    def __init__(self, size, device):
        if size < 8 or size % 8:
            raise ValueError('Vocabulary must consist of complete 8-bit groups')
        self.size = size
        self.bits = torch.empty((size, size//8), dtype=torch.uint8, device=device)
        self.offset = torch.arange(8, dtype=torch.uint8, device=device)

    @property
    def device(self):
        return self.bits.device

    def get_row(self, x):
        return ((self.bits[x, :, None] >> self.offset) & 1).flatten().bool()

    def get_col(self, y):
        return (self.bits[:, y//8] & (1 << (y%8))).bool()

    def at(self, x, y):
        return ((self.bits[x, y//8].long() >> (y%8)) & 1).bool()

    def _pack(self, start, rows):
        out = self.bits[start:start+len(rows)]
        out.zero_()
        for bit in range(8):
            out.bitwise_or_(rows[:, bit::8].byte() << bit)
        unpacked = ((out[:, :, None] >> self.offset) & 1).reshape_as(rows).bool()
        if not torch.equal(unpacked, rows):
            raise ValueError('Loss of information during bitmap packing')

    def check(self, config):
        sample = sorted({0, 1, 7, self.size//3, self.size//2, self.size-2, self.size-1})
        indices = torch.tensor(sample, device=self.device)
        by_column = torch.stack([self.get_col(j) for j in sample], dim=1)
        for i in sample:
            original = config.gen_green_list(torch.tensor(i)).bool()
            if (not torch.equal(self.get_row(i), original)
                    or not torch.equal(by_column[i], original[indices])
                    or not torch.equal(self.at(i, indices), original[indices])):
                raise ValueError('A regenerated DMark row or column differs')

    @classmethod
    @torch.inference_mode()
    def build(cls, config, device='cuda', batch=128):
        obj = cls(config.vocab_size, device)
        for start in range(0, obj.size, batch):
            count = min(obj.size-start, batch)
            rows = torch.empty((count, obj.size), dtype=torch.bool, device=device)
            for k in range(count):
                # gen_green_list invokes torch.manual_seed(prev_token * key).
                # No model sampling is done before the complete table is built.
                rows[k].copy_(config.gen_green_list(torch.tensor(start+k)))
            obj._pack(start, rows)
            if start and start % 16384 == 0:
                print('DMark packed through row', start, flush=True)
        obj.check(config)
        return obj
