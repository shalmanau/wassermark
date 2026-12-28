"""
CertMark: distortion-free multi-bit watermarking with certified decoding.

Encoder
-------
The message m (L bits) is split into C chunks of k_c bits. At every generation step the context
c_t = (y_{t-h}, ..., y_{t-1}) selects, through a keyed PRF, one chunk i_t, and the PRF argument
(msg, c_t, m_{i_t}) is expanded into one uniform u_t(v) per vocabulary entry v. The token is drawn by
Gumbel-max sampling from the deployed sampler's law p_t (temperature and truncation applied):

        y_t = argmax_v  log u_t(v) / p_t(v).

Gumbel-max is an exact sampler whenever u_t is independent of the past, so every generation is
distributed exactly as unwatermarked sampling, for every key and message. A context that already
occurred in the same generation would reuse its uniforms; such steps use a message-independent
argument (fresh, c_t, t) instead and are not scored by the decoders.

Model-agnostic decoder (text and key only)
------------------------------------------
For every chunk c and candidate value m', accumulate over the scored tokens
        S_c(m') = sum_t  -log(1 - u_t^{(m')}(y_t)).
Under a wrong candidate the uniforms are i.i.d. U(0,1) whatever the text, so S_c(m') ~ Gamma(n_c, 1)
exactly. The decoder outputs the argmax and the certificate
        delta_hat_c = min(1, (2^{k_c} - 1) * P[Gamma(n_c, 1) >= S_c(m_hat)]),
and returning m_hat only when delta_hat_c <= delta bounds the probability of a wrong chunk by delta.

Model-aware decoder (text, key, prompt and model)
-------------------------------------------------
Recomputes p_t = p_t(y_t) under the deployed sampler and scores each candidate with the robust
contamination-mixture likelihood ratio (eps > 0, the setting of all reported results)
        r_c(m') = sum_t  log[(1 - eps) f_{p_t}(u_t^{(m')}(y_t)) + eps],   f_p(u) = u^{1/p - 1} / p,
or, with eps = 0, with the exact log-likelihood ratio sum_t (1/p_t - 1) log u_t^{(m')}(y_t).
Its certificate uses the exact null law of the score under a wrong candidate (lattice upper bound
for eps > 0, saddlepoint approximation for eps = 0).
"""
import numpy as np
import torch
from transformers import LogitsProcessor
from scipy.special import gammaincc

# ---------------------------------------------------------------------------------------------
# Keyed pseudorandom function: a splitmix64 cascade. The three salts domain-separate the three
# uses of the PRF (chunk selection, message-carrying uniforms, fresh uniforms).
# ---------------------------------------------------------------------------------------------
_G1 = np.uint64(0x9E3779B97F4A7C15)
_G2 = np.uint64(0xD1B54A32D192ED03)
_G3 = np.uint64(0x8CB92BA72F3D8DD7)
_SALT_CHUNK = np.uint64(0x1F83D9ABFB41BD6B)
_SALT_MSG = np.uint64(0x5BE0CD19137E2179)
_SALT_FRESH = np.uint64(0x3C6EF372FE94F82B)


def _mix(x):
    """splitmix64 finaliser, elementwise on uint64 arrays (wraps mod 2^64)."""
    x = np.asarray(x, dtype=np.uint64)
    with np.errstate(over="ignore"):
        x = x ^ (x >> np.uint64(30))
        x = x * np.uint64(0xBF58476D1CE4E5B9)
        x = x ^ (x >> np.uint64(27))
        x = x * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return x


def _u64(i):
    return np.asarray(i, dtype=np.int64).astype(np.uint64)


def ctx_seed(key, ctx):
    """Keyed hash of the context h-gram (a tuple of token ids). Scalar uint64 (0-d array)."""
    with np.errstate(over="ignore"):
        s = _mix(_u64(key) * _G1 ^ _G2)
        for tok in ctx:
            s = _mix(s ^ (_u64(int(tok) + 1) * _G3))
    return s


def chunk_of(s, C):
    """Chunk index i_t selected by the context seed s."""
    return int(_mix(s ^ _SALT_CHUNK) % np.uint64(C))


def msg_seed(s, m):
    """Seed(s) of the message-carrying uniforms for chunk value(s) m; broadcasts over an array of m."""
    with np.errstate(over="ignore"):
        return _mix(s ^ _mix((_u64(m) + np.uint64(1)) * _G2 ^ _SALT_MSG))


def fresh_seed(s, pos):
    """Message-independent seed for a repeated context at generation step pos."""
    with np.errstate(over="ignore"):
        return _mix(s ^ _SALT_FRESH ^ _mix(_u64(pos) * _G3))


def uniforms(seed, v):
    """u(v) in (0,1) on the 53-bit midpoint grid; identical whether v is the whole vocabulary or one token."""
    with np.errstate(over="ignore"):
        x = _mix(seed + (_u64(v) + np.uint64(1)) * _G1)
    return ((x >> np.uint64(11)).astype(np.float64) + 0.5) * (2.0 ** -53)


def chunking(k, kc_max=16):
    """Chunk width k_c and number of chunks C: the largest width <= kc_max that divides k."""
    for kc in range(min(k, kc_max), 0, -1):
        if k % kc == 0:
            return kc, k // kc
    return k, 1


def sampler_law(scores_row, temp, top_p=1.0, top_k=0):
    """The deployed sampler's law P(. | prefix) as float64 numpy. Replicates the transformers warper
    chain (temperature, then top-k, then top-p) in float32 as transformers does, so that P is the law
    of the unwatermarked reference generation. -inf logits (banned n-grams, suppressed EOS) get P = 0."""
    sc = scores_row.float() / temp
    if top_k and top_k > 0:
        kth = torch.topk(sc, min(top_k, sc.shape[-1]))[0][..., -1, None]
        sc = sc.masked_fill(sc < kth, float("-inf"))
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(sc, descending=False)
        cum = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        remove = cum <= (1 - top_p)
        remove[..., -1:] = False                      # min_tokens_to_keep = 1
        sc = sc.masked_fill(remove.scatter(0, sorted_indices, remove), float("-inf"))
    return torch.softmax(sc.double(), dim=-1).cpu().numpy()


class CertMarkProcessor(LogitsProcessor):
    """CertMark encoder as a transformers logits processor (batch size 1).

    transformers runs custom logits processors after its own processors (no-repeat n-gram, minimum
    length) and before the warpers. The processor therefore applies the full warper chain itself
    (sampler_law), draws the token by Gumbel-max and returns a point mass on it, which the warpers and
    the final multinomial draw leave unchanged.

    The context of a step is the last h ids of prompt + generated text, so the first h steps use the
    tail of the prompt; the decoders, which see only the generated text, start scoring at position h.
    """

    def __init__(self, message: str, key: int, temp: float, h: int = 3, top_p: float = 1.0, top_k: int = 0,
                 chunk_bits: int = 16):
        self.key, self.temp, self.h = int(key), float(temp), int(h)
        self.top_p, self.top_k = (1.0 if top_p is None else float(top_p)), int(top_k or 0)
        self.k = len(message)
        self.kc, self.C = chunking(self.k, chunk_bits)
        self.chunks = [int(message[i * self.kc:(i + 1) * self.kc], 2) for i in range(self.C)]
        self.seen = set()                             # contexts used so far in this generation
        self.pos = 0
        self.topk_records = {'top1': [], 'top5': [], 'top10': []}   # distortion metrics of the harness

    def __call__(self, input_ids, scores):
        for k, n in (('top1', 1), ('top5', 5), ('top10', 10)):
            self.topk_records[k].append(torch.topk(scores[0], k=n).indices.tolist())
        p = sampler_law(scores[0], self.temp, self.top_p, self.top_k)
        ctx = tuple(int(x) for x in input_ids[0].tolist()[-self.h:])
        s = ctx_seed(self.key, ctx)
        if ctx in self.seen:                          # repeated context: carries no message, not scored
            seed = fresh_seed(s, self.pos)
        else:
            self.seen.add(ctx)
            seed = msg_seed(s, self.chunks[chunk_of(s, self.C)])
        u = uniforms(seed, np.arange(p.shape[0]))
        with np.errstate(divide="ignore", invalid="ignore"):
            g = np.where(p > 0, np.log(u) / p, -np.inf)   # Gumbel-max: argmax_v u(v)^(1/p(v))
        v = int(np.argmax(g))
        self.pos += 1
        out = torch.full_like(scores, float("-inf"))
        out[0, v] = 0.0
        return out


# ---------------------------------------------------------------------------------------------
# Null tails of the model-aware scores
# ---------------------------------------------------------------------------------------------
def tail_weighted(w, s):
    """P[ sum_t w_t log U_t >= s ] for i.i.d. U(0,1) (s < 0): the null upper tail of the exact
    log-likelihood-ratio score (eps = 0). -sum_t w_t log U_t is a weighted sum of unit exponentials;
    Lugannani-Rice saddlepoint approximation on K(l) = -sum_t log(1 + l w_t)."""
    from scipy.stats import norm
    from scipy.optimize import brentq
    w = np.asarray(w, float); w = w[w > 0]
    if len(w) == 0:
        return 1.0
    if s <= -w.sum():
        return 1.0
    K = lambda l: -np.sum(np.log1p(l * w)); K1 = lambda l: -np.sum(w / (1 + l * w)); K2 = lambda l: np.sum(w ** 2 / (1 + l * w) ** 2)
    hi = 1.0
    while K1(hi) < s and hi < 1e300:
        hi *= 2
    if K1(hi) < s:                                   # numerically out of reach: no certificate
        return 1.0
    lam = brentq(lambda l: K1(l) - s, 0.0, hi, xtol=1e-300)   # relative tolerance only: lambda can be tiny
    wq = np.sqrt(max(2 * (lam * s - K(lam)), 0.0)); uq = lam * np.sqrt(K2(lam))
    if wq < 1e-8:
        return 0.5
    return float(min(1.0, max(0.0, 1 - norm.cdf(wq) - norm.pdf(wq) * (1 / wq - 1 / uq))))


def tail_robust_lattice(ps, s, eps, step=0.002, floor=1e-10):
    """Upper bound on the null tail P[ sum_t s_{p_t,eps}(U_t) >= s ], U_t i.i.d. U(0,1), of the robust
    score. Each summand s_{p,eps}(U) = log(eps + (1-eps) f_p(U)) has the explicit distribution function
    F(x) = (p (e^x - eps) / (1-eps))^(p/(1-p)) on (log eps, log(eps + (1-eps)/p)). It is discretised on
    the lattice step*Z, the mass of ((k-1) step, k step] being placed at k step, which is a stochastic
    upper bound of the summand; the lattice masses are convolved by FFT and the tail is summed from the
    first lattice point >= s. The result upper-bounds the exact tail (a valid, slightly conservative
    certificate); `floor` guards the FFT round-off."""
    ps = np.asarray(ps, float); ps = ps[(ps > 0.0) & (ps < 1.0)]
    n = len(ps)
    if n == 0:
        return 1.0 if s <= 0 else 0.0
    a = np.log(eps); his = np.log(eps + (1.0 - eps) / ps)
    if s <= n * a:
        return 1.0
    k0 = int(np.floor(a / step))                      # common lower lattice index of every summand
    lens = [int(np.ceil(h / step)) - k0 + 1 for h in his]
    N = sum(lens) - n + 1; Nfft = 1 << int(np.ceil(np.log2(N + 1)))
    spec = np.ones(Nfft // 2 + 1, dtype=complex)
    for p, h, ln in zip(ps, his, lens):
        x = (k0 + np.arange(ln)) * step
        z = np.clip((p * (np.exp(np.clip(x, a, h)) - eps)) / (1.0 - eps), 0.0, 1.0)
        cdf = np.where(x >= h, 1.0, z ** (p / (1.0 - p)))
        m = np.zeros(Nfft); m[:ln] = np.diff(np.concatenate([[0.0], cdf]))
        spec *= np.fft.rfft(m)
    mass = np.fft.irfft(spec, Nfft)[:N]
    j0 = int(np.ceil(s / step - n * k0 - 1e-9))         # first lattice offset with value >= s
    if j0 >= N:
        return 0.0
    return float(min(1.0, max(floor, mass[max(j0, 0):].sum())))


class CertMarkDetector:
    """Both CertMark decoders.

    detect(texts)                      model-agnostic decoder: text and key only.
    detect_modelaware(prompts, texts)  model-aware decoder: also runs the model on prompt + text.

    Both decode the texts of one user jointly and return the decoded bit string; self.last holds the
    per-chunk certificates ('cert') and numbers of scored tokens ('n').

    Scored positions: position j of a text is scored when j >= h, its context (the h preceding ids) has
    not occurred earlier in the same text, and the (context, token) pair has not been scored in an
    earlier text of the same call (a repeated pair has the same uniforms and would be counted twice).
    """

    def __init__(self, tokenizer, bits: int, key: int, h: int = 3, chunk_bits: int = 16, model=None,
                 temp: float = 0.7, eps: float = 0.1, top_p: float = 0.9, ngram: int = 5,
                 prompt_max_length=None):
        self.tok, self.k, self.key, self.h = tokenizer, int(bits), int(key), int(h)
        self.kc, self.C = chunking(self.k, chunk_bits)
        self.model, self.temp, self.eps = model, float(temp), float(eps)
        self.top_p, self.ngram = float(top_p), int(ngram)
        self.prompt_max_length = prompt_max_length
        self.last = None

    # ----------------------------------------------------------------------------------------
    # model-agnostic decoder
    # ----------------------------------------------------------------------------------------
    def scores_ids(self, id_lists):
        """Text-only scores S[c, m'] and numbers of scored tokens n[c] for the given token-id lists."""
        K = 1 << self.kc
        cand = np.arange(K)
        S = np.zeros((self.C, K))
        n = np.zeros(self.C, dtype=np.int64)
        pairs = set()                                 # (context, token) pairs scored in this call
        for ids in id_lists:
            seen = set()
            for j in range(self.h, len(ids)):
                ctx = tuple(int(x) for x in ids[j - self.h:j])
                if ctx in seen:
                    continue
                seen.add(ctx)
                if (ctx, ids[j]) in pairs:
                    continue
                pairs.add((ctx, ids[j]))
                s = ctx_seed(self.key, ctx)
                i = chunk_of(s, self.C)
                S[i] += -np.log1p(-uniforms(msg_seed(s, cand), ids[j]))
                n[i] += 1
        return S, n

    def detect(self, texts):
        S, n = self.scores_ids([self.tok(t, add_special_tokens=False).input_ids for t in texts])
        K = 1 << self.kc
        out, certs = "", []
        for i in range(self.C):
            a = int(np.argmax(S[i]))
            out += format(a, f"0{self.kc}b")
            # certificate: (K-1) * P[Gamma(n_c, 1) >= winning score]
            certs.append(min(1.0, (K - 1) * float(gammaincc(n[i], S[i, a]))) if n[i] > 0 else 1.0)
        self.last = {"decoded": out, "cert": certs, "n": n.tolist()}
        return out

    # ----------------------------------------------------------------------------------------
    # model-aware decoder
    # ----------------------------------------------------------------------------------------
    @torch.no_grad()
    def token_probs(self, prompt, gid):
        """p_t(y_t) under the deployed sampler, replicated: the prompt truncated as in generation, the
        generate() processors that run before the warpers (EOS suppressed for the whole fixed-length
        budget, no-repeat n-gram ban over prompt + prefix), then temperature and top-p."""
        pml = self.prompt_max_length or (2048 - len(gid))          # generation: 2048 - tokens per prompt
        pid = self.tok(prompt, return_tensors="pt", add_special_tokens=True, truncation=True, max_length=pml).input_ids[0]
        ids = torch.cat([pid, torch.tensor(gid, dtype=pid.dtype)])[None].to(self.model.device)
        logits = self.model(ids).logits[0, len(pid) - 1:-1].float()
        full = ids[0].tolist(); NG = self.ngram
        out = np.zeros(len(gid))
        eos = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        eos = [self.tok.eos_token_id] if eos is None else ([eos] if isinstance(eos, int) else list(eos))
        for j in range(len(gid)):
            lg = logits[j].clone(); lg[eos] = float("-inf")
            L0 = len(pid) + j
            if NG > 0 and L0 >= NG - 1:
                key = tuple(full[L0 - (NG - 1):L0])
                banned = [full[a + NG - 1] for a in range(L0 - (NG - 1)) if tuple(full[a:a + NG - 1]) == key]
                if banned:
                    lg[banned] = float("-inf")
            out[j] = sampler_law(lg, self.temp, self.top_p, 0)[gid[j]]
        return out

    def detect_modelaware(self, prompts, texts):
        K = 1 << self.kc; cand = np.arange(K)
        S = np.zeros((self.C, K)); W = [[] for _ in range(self.C)]
        pairs = set()
        for prompt, text in zip(prompts, texts):
            gid = self.tok(text, add_special_tokens=False).input_ids
            p = self.token_probs(prompt, gid); seen = set()
            for j in range(self.h, len(gid)):
                ctx = tuple(int(x) for x in gid[j - self.h:j])
                if ctx in seen:
                    continue
                seen.add(ctx)
                if (ctx, gid[j]) in pairs:
                    continue
                pairs.add((ctx, gid[j]))
                pj = float(p[j])
                if pj <= 0.0 or pj >= 1.0:
                    # p = 1: the sampler was certain, no evidence; p = 0: the token is outside the
                    # recomputed law (e.g. edited text), no evidence either
                    continue
                s = ctx_seed(self.key, ctx); i = chunk_of(s, self.C)
                u = uniforms(msg_seed(s, cand), gid[j])
                if self.eps > 0:
                    # robust score: each scored token is watermarked with prior 1-eps and foreign (edited,
                    # pasted) with prior eps; bounded below by log(eps), so no single token dominates
                    f = (1.0 / pj) * u ** (1.0 / pj - 1.0)
                    S[i] += np.log((1.0 - self.eps) * f + self.eps); W[i].append(pj)
                else:
                    # exact log-likelihood ratio, up to a candidate-independent constant
                    w = 1.0 / pj - 1.0
                    S[i] += w * np.log(u); W[i].append(w)
        out, certs, n = "", [], []
        for i in range(self.C):
            a = int(np.argmax(S[i])); out += format(a, f"0{self.kc}b")
            if not W[i]:
                certs.append(1.0)
            elif self.eps > 0:
                certs.append(min(1.0, (K - 1) * tail_robust_lattice(W[i], float(S[i, a]), self.eps)))
            else:
                certs.append(min(1.0, (K - 1) * tail_weighted(W[i], float(S[i, a]))))
            n.append(len(W[i]))
        self.last = {"decoded": out, "cert": certs, "n": n}
        return out
