"""Single imported adapter for CPU replay and the on-device split control."""
from research.certmark import channel, upstream as cm

WIDTHS = (2,8,16)


class ChunkWriter(channel.Writer):
    """The source processor orders the high chunk first and uses the context to select an index."""
    def __init__(self,tok,mode,key,b,message,rng,prompt,*,synthetic_tail=False):
        if b not in WIDTHS:
            raise ValueError('unsupported chunk width')
        super().__init__(tok,mode,key,16,message,rng,prompt,synthetic_tail=synthetic_tail)
        self.b,self.c = cm.chunking(16,b)
        self.chunks = [(message>>(16-b*(j+1)))% (1<<b) for j in range(self.c)]

    def winner(self,addr,pos,candidates,masses):
        message = self.message
        self.message = self.chunks[cm.chunk_of(cm.ctx_seed(self.key,addr),self.c)]
        try:
            return super().winner(addr,pos,candidates,masses)
        finally:
            self.message = message
